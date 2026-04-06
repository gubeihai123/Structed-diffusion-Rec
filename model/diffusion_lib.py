import torch
import numpy as np
import scipy.sparse as sp

from model.RecModel import timestep_embedding

import sys

class DiffusionSchedule:
    def __init__(self, schedule_fn, num_steps, is_constant=True):
        self._schedule_fn = schedule_fn
        self.num_steps = num_steps

    def __call__(self, step):
        return self._schedule_fn(step)

    def __repr__(self):
        return f"DiffusionSchedule(steps: {self.num_steps})"
    
def create_noise_schedule(sigma_min, sigma_max, schedule_type):
    # print(sigma_min, sigma_max, schedule_type)
    if schedule_type == 'linear':
        def step_fn(step):
            return torch.linspace(sigma_min, sigma_max, steps=step)
    else:
        raise NotImplementedError
    return step_fn


class DiscreteDiffusionAbsorb():
    def __init__(self, 
                 world, 
                 noise_schedule, 
                 pad_dim,
                 train_data=None):
        self.world = world
        self.pad_dim = pad_dim
        self.noise_schedule = noise_schedule
        self.num_steps= world.args.num_step
        self.device = world.device
        self.consistency_mode = world.args.consistency_mode
        self.consistency_scale = world.args.consistency_scale
        self.consistency_step = int(self.num_steps/ self.world.args.consistency_scale)
        
        # self.sigma = torch.cat((torch.tensor([0.0]), self.noise_schedule(self.num_steps))).double()
        self.sigma = self.noise_schedule(self.num_steps).double().to(self.device)
        self.item_freq_lambda = world.args.item_freq_lambda
        self.gaussian_sigma = self.num_steps / world.args.gaussian_scale
        self.anti_pop_enable = bool(getattr(world.args, 'anti_pop_enable', False))
        self.anti_pop_alpha = float(getattr(world.args, 'anti_pop_alpha', 0.7))
        self.anti_pop_tau = float(getattr(world.args, 'anti_pop_tau', 0.5))
        self.anti_pop_lambda = float(getattr(world.args, 'anti_pop_lambda', 0.1))
        self.anti_pop_topk = int(getattr(world.args, 'anti_pop_topk', 64))
        self.anti_pop_pop_floor = float(getattr(world.args, 'anti_pop_pop_floor', 1e-3))
        self.anti_pop_logit_clip = float(getattr(world.args, 'anti_pop_logit_clip', 20.0))
        self.anti_pop_coupling_mode = str(getattr(world.args, 'anti_pop_coupling_mode', 'interpolate'))
        self.anti_pop_sampling_scale = float(getattr(world.args, 'anti_pop_sampling_scale', 0.0))
        self.neighbor_idx = None
        self.neighbor_score = None
        self._invalid_neighbor_idx = -1

        if self.anti_pop_enable and train_data is not None and hasattr(train_data, 'UserItemNet'):
            self._build_anti_pop_graph(train_data)
        print('Gaussian sigma: ', self.gaussian_sigma )
        
        
        # formatted = [f"{x.item():.4f}" for x in self.sigma]
        # print(formatted)

    def _build_anti_pop_graph(self, train_data):
        user_item = train_data.UserItemNet.tocsr().astype(np.float32)
        cooc = (user_item.T @ user_item).tocsr()
        cooc.setdiag(0)
        cooc.eliminate_zeros()

        row_sum = np.asarray(cooc.sum(axis=1)).reshape(-1)
        coo = cooc.tocoo()
        union = row_sum[coo.row] + row_sum[coo.col] - coo.data
        sim = np.divide(coo.data, union, out=np.zeros_like(coo.data), where=union > 0)

        pop = train_data.item_freq_tensor.detach().cpu().numpy().astype(np.float32)
        n_items = cooc.shape[0]
        pop = pop[:n_items]
        pop = np.clip(pop, self.anti_pop_pop_floor, 1.0)

        scores = sim / ((pop[coo.col] ** self.anti_pop_alpha) * self.anti_pop_tau + 1e-12)
        scores = np.clip(scores, 0.0, self.anti_pop_logit_clip)
        score_csr = sp.csr_matrix((scores, (coo.row, coo.col)), shape=cooc.shape)

        k = max(1, self.anti_pop_topk)
        neighbor_idx = torch.full((n_items, k), self._invalid_neighbor_idx, dtype=torch.long)
        neighbor_score = torch.zeros((n_items, k), dtype=torch.float32)

        indptr = score_csr.indptr
        indices = score_csr.indices
        data = score_csr.data
        for i in range(n_items):
            start, end = indptr[i], indptr[i + 1]
            row_idx = indices[start:end]
            row_score = data[start:end]
            if row_score.size == 0:
                continue
            if row_score.size > k:
                keep = np.argpartition(row_score, -k)[-k:]
                row_idx = row_idx[keep]
                row_score = row_score[keep]
            order = np.argsort(-row_score)
            row_idx = row_idx[order]
            row_score = row_score[order]
            length = row_idx.shape[0]
            neighbor_idx[i, :length] = torch.from_numpy(row_idx.astype(np.int64))
            neighbor_score[i, :length] = torch.from_numpy(row_score.astype(np.float32))

        self.neighbor_idx = neighbor_idx.to(self.device)
        self.neighbor_score = neighbor_score.to(self.device)
        print(f'Anti-pop graph built: n_items={n_items}, topk={k}, alpha={self.anti_pop_alpha}, tau={self.anti_pop_tau}')

    def _compute_structural_bias(self, x_start, base_absorb_prob, t):
        if (not self.anti_pop_enable) or self.neighbor_idx is None or self.neighbor_score is None:
            return torch.zeros_like(base_absorb_prob)

        seq = x_start.long()
        valid_seq = seq != self.pad_dim
        max_item_idx = self.neighbor_idx.shape[0] - 1
        # Pad tokens can be outside the item-id range used to build neighbor tables.
        seq_safe = torch.where(valid_seq, seq.clamp(min=0, max=max_item_idx), torch.zeros_like(seq))
        batch_size, seq_len = seq.shape

        # Gather sparse top-k neighbors for each item position.
        neigh_idx = self.neighbor_idx[seq_safe].view(batch_size, seq_len, -1)
        neigh_score = self.neighbor_score[seq_safe].view(batch_size, seq_len, -1)

        # Map sequence neighbors into pairwise logits A_{i,j}.
        seq_expand = seq.unsqueeze(1).unsqueeze(2)
        match = neigh_idx.unsqueeze(-1) == seq_expand
        pair_scores = (match.float() * neigh_score.unsqueeze(-1)).sum(dim=2)
        has_edge = match.any(dim=2)

        valid_j = valid_seq.unsqueeze(1).expand(-1, seq_len, -1)
        valid_i = valid_seq.unsqueeze(2).expand(-1, -1, seq_len)
        non_diag = ~torch.eye(seq_len, dtype=torch.bool, device=seq.device).unsqueeze(0)
        valid_pair = has_edge & valid_j & valid_i & non_diag

        logits = torch.where(valid_pair, pair_scores, torch.full_like(pair_scores, -1e9))
        logits = torch.clamp(logits, min=-self.anti_pop_logit_clip, max=self.anti_pop_logit_clip)
        weights = torch.softmax(logits, dim=-1) * valid_pair.float()
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-12)

        expected_mask = base_absorb_prob * valid_seq.float()
        structural_bias = (weights * expected_mask.unsqueeze(1)).sum(dim=-1)
        structural_bias = torch.clamp(structural_bias, min=0.0, max=0.999)
        return structural_bias

    def _fuse_absorb_prob(self, base_absorb_prob, structural_bias, lambda_dynamic):
        if self.anti_pop_coupling_mode == 'protect':
            # Protective coupling: keep anchors when neighbors are likely absorbed.
            fused = base_absorb_prob * (1.0 - lambda_dynamic * structural_bias)
        else:
            # Convex interpolation keeps probabilities in range and avoids hard clipping artifacts.
            fused = (1.0 - lambda_dynamic) * base_absorb_prob + lambda_dynamic * structural_bias
        return fused
    
    def sample_t(self, size=(1,)):
        """Samples batches of time steps to use."""
        if self.consistency_mode == 'freq_inference':
            return torch.randint(low=1, high=self.num_steps, size=size, device=self.device)
        else:
            return torch.randint(low=self.consistency_step, high=self.num_steps, size=size, device=self.device)
        
    def calculate_absorb_prob(self, item_freq, t):
        t = t - int(self.num_steps/2)
        t = t.unsqueeze(1).expand_as(item_freq)
        prob = t - item_freq
        prob = torch.exp(- (prob ** 2) / (2 * self.gaussian_sigma ** 2))
        prob = prob * item_freq
        prob = prob* self.item_freq_lambda
        return prob
    
    def predict_x_neg(self, model, x_negs, t):
        sigma_t = self.sigma[t]
        absorb_prob = sigma_t.unsqueeze(1).expand(-1, x_negs.shape[1]-1)
        absorb_mask = (torch.rand_like(absorb_prob) < absorb_prob).int()
        zero_col = torch.zeros(absorb_mask.size(0), 1, device=absorb_mask.device)
        absorb_mask = torch.cat([zero_col, absorb_mask], dim=1)
        absorb_mask = absorb_mask.unsqueeze(-1).expand(-1, -1, x_negs.shape[-1])
        pad = model.get_padding()
        pad_expanded = pad.view(1, 1, 128)
        x_negs_t = torch.where(absorb_mask.bool(), pad_expanded, x_negs)
        x_negs_pred = model(x_negs_t, absorb_mask.bool())
        return x_negs_pred
        # has_nan = torch.isnan(x_negs_pred).any()
        # print("Contains NaN:", has_nan.item())
        # sys.exit()

    def noise_fn(self, x_start, t, item_freq, structural_scale=1.0):
        # n = 5
        # t[n] = 10
        sigma_t = self.sigma[t]
        absorb_prob = self.calculate_absorb_prob(item_freq, t)
        base_absorb_prob = sigma_t.unsqueeze(1).expand_as(absorb_prob) - absorb_prob
        base_absorb_prob = torch.clamp(base_absorb_prob, min=0.0, max=0.999)

        if self.anti_pop_enable:
            structural_bias = self._compute_structural_bias(x_start, base_absorb_prob, t)
            time_decay = 1.0 - (t.float() / float(max(1, self.num_steps)))
            time_decay = time_decay.unsqueeze(1).expand_as(base_absorb_prob)
            lambda_dynamic = self.anti_pop_lambda * structural_scale * time_decay
            lambda_dynamic = torch.clamp(lambda_dynamic, min=0.0, max=1.0)
            absorb_prob = self._fuse_absorb_prob(base_absorb_prob, structural_bias, lambda_dynamic)
        else:
            absorb_prob = base_absorb_prob

        absorb_prob = torch.clamp(absorb_prob, min=0.0, max=0.999)
        absorb_indices = torch.rand(*x_start.shape, device=item_freq.device) < absorb_prob
        x_t = torch.where(absorb_indices, torch.tensor(self.pad_dim, device=x_start.device), x_start)
        # print(x_start[n])
        # print(item_freq[n])
        # print(t[n])
        # print(sigma_t[n])
        # print(absorb_prob[n])
        # print(absorb_indices[n])
        # print(x_t[n])
        return x_t, absorb_prob
        
    def one_step_denoise_fn(self, x_start, prob_at_time_t, t, item_freq, absorb_prob=None):
        if self.consistency_mode == 'freq_inference':
            t2 = t - self.consistency_step
            t2 = torch.clamp(t2, min=0, max=self.num_steps)
            mask = (prob_at_time_t==self.pad_dim).long()
            denoise = item_freq.masked_fill(mask == 0, float('-inf'))
            max_indices = denoise.argmax(dim=1)
            denoise_indices = torch.nn.functional.one_hot(max_indices, num_classes=denoise.size(1))
            prob_at_time_t2 = torch.where(denoise_indices == 1, x_start, prob_at_time_t)
            return prob_at_time_t2, t2
        elif self.consistency_mode == 'euler_solver':
            # print(self.consistency_scale)
            t2 = t - self.consistency_step
            t2 = torch.clamp(t2, min=0, max=self.num_steps)
            denoise_prob = 1 - (absorb_prob - (absorb_prob / self.consistency_scale))
            denoise_indices = torch.rand(*x_start.shape, device=item_freq.device) < denoise_prob
            prob_at_time_t2 = torch.where(denoise_indices, x_start, prob_at_time_t)
            return prob_at_time_t2, t2
        elif self.consistency_mode == 'p_reverse':
            t2 = t - self.consistency_step
            t2 = torch.clamp(t2, min=0, max=self.num_steps)
            prob_at_time_t2,_ = self.noise_fn(x_start, t2, item_freq)
            return prob_at_time_t2, t2
            # m = 799
            # print(absorb_prob[m])
            # print(denoise_prob[m])
            # print(denoise_indices[m])
            # print(t[m])
            # print(t2[m])
            # print(prob_at_time_t[m])
            # print(mask[m])
            # print(denoise[m])
            # print(denoise_indices.shape)
            # print(denoise_indices[m])
            # print(x_start[m])
            # print(prob_at_time_t[m])
            # print(prob_at_time_t2[m])
            # sys.exit()
    
    def sampling(self, users, batch_data, item_freq, model):
        mask = (batch_data != model.padding_idx).long()
        user_emb = model.get_user_embeddings(users).unsqueeze(1)
        
        if self.world.config_sampling['sampling_scale'] == 0:
            t = torch.full((batch_data.shape[0],), self.num_steps).to(self.world.device)
            t_emb = timestep_embedding(t, user_emb.shape[-1], t.device).unsqueeze(1)
            
            user_emb = user_emb + t_emb
            x_t = model.get_padding().view(1, 1, user_emb.shape[-1])
            x_t = x_t.expand(batch_data.shape[0], batch_data.shape[1], user_emb.shape[-1])

            mask = torch.ones(batch_data.shape, dtype=torch.int, device=batch_data.device)
            x_t = torch.cat([user_emb, x_t], dim=1)
            zero_column = torch.zeros(mask.size(0), 1, device=mask.device, dtype=mask.dtype)
            mask = torch.cat([zero_column, mask], dim=1)
            output = model(x_t, mask.bool())
        else:
            sampling_steps = torch.linspace(0, self.world.config_sampling['sampling_num_step']-1, steps=self.world.config_sampling['sampling_scale']).long()
            x_start = batch_data.to(self.world.device)
            for i in reversed(range(sampling_steps.size(0))):
                t = torch.full((batch_data.shape[0],), sampling_steps[i]).to(self.world.device)
                batch_data, _ = self.noise_fn(x_start, t, item_freq, structural_scale=self.anti_pop_sampling_scale)
                # print(x_start[0])
                mask = (batch_data == model.padding_idx).long()
                t_emb = timestep_embedding(t, user_emb.shape[-1], t.device).unsqueeze(1)
                user_emb_t = user_emb + t_emb

                x_t = model.getItemEmbedding(batch_data)
                # x_t = model.embedding_item.weight[torch.tensor(batch_data).long()]                  
                # mask = mask.unsqueeze(-1).repeat(1, 1, x_t.shape[-1])
                x_t = torch.cat([user_emb_t, x_t], dim=1)
                zero_column = torch.zeros(mask.size(0), 1, device=mask.device, dtype=mask.dtype)
                mask = torch.cat([zero_column, mask], dim=1)
                output = model(x_t, mask.bool())

                if sampling_steps[i] != 0:
                    item_emb = output[:, 1:, :]
                    x_start = model.emb_to_item(item_emb)
                    x_start = x_start.view(batch_data.shape)


        if self.world.config_sampling['sampling_type'] == 'first':
            user_emb_i = output[:, :1, :]
        elif self.world.config_sampling['sampling_type'] == 'agg':
            items_emb = output[:, 1:, :]
            if self.world.args.aggregation_type == 'mean':
                user_emb_i = items_emb.mean(dim=1, keepdim=True)
            elif self.world.args.aggregation_type == 'sum':
                user_emb_i = items_emb.sum(dim=1, keepdim=True)
        elif self.world.config_sampling['sampling_type'] == 'recover':
            items_emb = output[:, 1:, :]
            x_recover = model.emb_to_item(items_emb)
            x_recover = x_recover.view(batch_data.shape)
            items_emb = model.embedding_item.weight[x_recover.long()]
            if self.world.args.aggregation_type == 'mean':
                user_emb_i = items_emb.mean(dim=1, keepdim=True)
            elif self.world.args.aggregation_type == 'sum':
                user_emb_i = items_emb.sum(dim=1, keepdim=True)
        return user_emb_i

        
    def get_qt2_qt_from_x0(self, x_start, item_freq, t,
                           make_one_hot = False,
                           noise_t_0 = True):
        if make_one_hot:
            x_start = torch.nn.functional.one_hot(x_start, num_classes=self.pad_dim)
        
        prob_at_time_t, absorb_prob = self.noise_fn(x_start, t, item_freq)
        prob_at_time_t = torch.where(t.unsqueeze(1).expand_as(x_start) == 0, x_start, prob_at_time_t)
        prob_at_time_t2, t2 = self.one_step_denoise_fn(x_start, prob_at_time_t, t, item_freq, absorb_prob)
        # prob_at_time_t2 = torch.where(t2.unsqueeze(1).expand_as(x_start) == 0, x_start, prob_at_time_t2)
        prob_at_time_t2 = torch.where(t2.unsqueeze(1).expand_as(x_start) < self.consistency_step, x_start, prob_at_time_t2)
        mask = (prob_at_time_t2 == self.pad_dim).any(dim=1).int() 
        t2[mask == 0] = 0

        del absorb_prob
            
        return prob_at_time_t, prob_at_time_t2, t2
    
    def denoise(self, model, x_t, mask, t):
        model_output = model(x_t, mask)
        return model_output
        











        