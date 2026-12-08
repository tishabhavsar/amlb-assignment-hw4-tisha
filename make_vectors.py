"""make_vectors.py -- reproduces stocks.csv and managers.csv offline.

Inputs : data/holdings.csv, data/filings.csv, data/companies.csv, data/manager_info.csv, external.parquet
Outputs: stocks.csv, managers.csv   (16 numbers per row)

Usage  : python make_vectors.py            (writes next to this file)
Method (see design.md):
  * stock content  c_s = [PCA16(bge-base embedding of business text), 0.3*SIC2 one-hot, 0.3*SIC3 one-hot, new-listing flag]
  * stock vector   q_s = c_s @ W  (+ r_s for stocks that have holdings; r_s is randomly dropped while training)
  * manager vector p_m free
  * logit(m, s, quarter) = tau * cos(p_m, q_s) + b, weighted binary cross-entropy on held / not held
  * 5 seeds are trained, rotated onto seed 0 by orthogonal Procrustes (cosine is rotation invariant) and averaged.
Only holdings filed on or before 2026-03-02 are read.
"""
import os
import numpy as np
import pandas as pd
import torch
from scipy.linalg import orthogonal_procrustes

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOFF = pd.Timestamp('2026-03-02')
K = 16
HYPER = dict(npc=16, sic_w=0.3, steps=250, lr=0.03, tau0=8.0, wd=1e-3, resid_l2=1e-3, p_drop=0.5, pos_w=8.0,
             qw=(0.25, 0.5, 0.75, 1.0), n_ens=5)

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def content_features(ext, status, npc, sic_w):
    E = np.stack(ext['emb_bge'].values).astype(np.float64)
    E = E - E.mean(0)
    U, S, Vt = np.linalg.svd(E, full_matrices=False)
    Vt = Vt[:npc] * np.sign(Vt[:npc][np.arange(npc), np.abs(Vt[:npc]).argmax(1)])[:, None]  # fix signs
    Z = E @ Vt.T
    Z = Z / Z[:, 0].std()
    parts = [Z]
    sic = ext['sic_header'].astype(str).values
    for lv in (2, 3):
        codes = [x[:lv] for x in sic]
        u = sorted(set(codes))
        parts.append(sic_w * np.array([[1.0 if c == v else 0.0 for v in u] for c in codes]))
    parts.append((status != 'established').astype(float)[:, None])  # new-listing flag
    return np.concatenate(parts, 1)


def build_training(H, F, C, mi, si, quarters):
    """cells = (filed investor) x (stock already trading at that quarter-end); label = held."""
    cells = []
    for qi, q in enumerate(quarters):
        h = H[H.quarter_end == q]
        Y = np.zeros((len(mi), len(si)))
        Y[h.manager_id.map(mi).values, h.stock_id.map(si).values] = 1
        fm = np.zeros(len(mi), bool)
        fm[F[F.quarter_end == q].manager_id.map(mi).values] = True
        trading = ((C.status == 'established') | (C.listing_date <= q)).values
        cells.append((Y, fm, trading))
    return cells


def fit_one(content, cells, warm, hp, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    X = torch.tensor(content, dtype=torch.float64)
    d = X.shape[1]
    P = torch.nn.Parameter(0.1 * torch.randn(200, K, generator=g, dtype=torch.float64))
    W = torch.nn.Parameter(0.1 * torch.randn(d, K, generator=g, dtype=torch.float64))
    R = torch.nn.Parameter(torch.zeros(197, K, dtype=torch.float64))
    tau = torch.nn.Parameter(torch.tensor(hp['tau0'], dtype=torch.float64))
    b = torch.nn.Parameter(torch.tensor(-3.0, dtype=torch.float64))
    opt = torch.optim.Adam([P, W, R, tau, b], lr=hp['lr'])
    Ms, Ss, Ys, Ws = [], [], [], []
    for qi, (Y, fm, trading) in enumerate(cells):
        mm, ss = np.where(fm)[0], np.where(trading)[0]
        M, S = np.meshgrid(mm, ss, indexing='ij')
        M, S = M.ravel(), S.ravel()
        y = Y[M, S]
        Ms.append(M); Ss.append(S); Ys.append(y)
        Ws.append(hp['qw'][qi] * (1 + (hp['pos_w'] - 1) * y))
    M = torch.tensor(np.concatenate(Ms)); S = torch.tensor(np.concatenate(Ss))
    Yl = torch.tensor(np.concatenate(Ys), dtype=torch.float64); Wt = torch.tensor(np.concatenate(Ws), dtype=torch.float64)
    warm_t = torch.tensor(warm, dtype=torch.float64).unsqueeze(1)
    nrm = torch.nn.functional.normalize
    for _ in range(hp['steps']):
        opt.zero_grad()
        keep = (torch.rand(197, 1, generator=g, dtype=torch.float64) > hp['p_drop']).double()
        Q = X @ W + R * warm_t * keep
        logit = tau * (nrm(P, dim=1)[M] * nrm(Q, dim=1)[S]).sum(1) + b
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit, Yl, reduction='none') * Wt).sum() / Wt.sum()
        loss = loss + hp['wd'] * ((P ** 2).sum() + (W ** 2).sum()) + hp['resid_l2'] * (R ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Q = X @ W + R * warm_t
    return P.detach().numpy(), Q.detach().numpy()


def build(H, F, C, MI, ext, quarters, hp=HYPER):
    mi = {m: i for i, m in enumerate(MI.manager_id)}
    si = {s: i for i, s in enumerate(C.stock_id)}
    status = C.status.values
    content = content_features(ext, status, hp['npc'], hp['sic_w'])
    cells = build_training(H, F, C, mi, si, quarters)
    held_ever = sum(Y.sum(0) for Y, _, _ in cells)
    seen = np.zeros(197, bool)
    for _, _, trading in cells: seen |= trading
    zero = (status != 'established') & (held_ever == 0)       # listed, never held by anyone: dropped from training
    # drop zero-held stocks from training cells; warm = has training cells and holders
    cells = [(Y, fm, tr & ~zero) for Y, fm, tr in cells]
    warm = seen & ~zero
    outs = [fit_one(content, cells, warm, hp, seed=e) for e in range(hp['n_ens'])]
    nrm = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)
    P0 = nrm(outs[0][0]); Ps, Qs = [P0], [nrm(outs[0][1])]
    for P, Q in outs[1:]:
        Rm, _ = orthogonal_procrustes(nrm(P), P0)
        Ps.append(nrm(P) @ Rm); Qs.append(nrm(Q) @ Rm)
    return np.mean(Ps, 0), np.mean(Qs, 0)


def main():
    C = pd.read_csv(os.path.join(HERE, 'data/companies.csv'), parse_dates=['listing_date'])
    MI = pd.read_csv(os.path.join(HERE, 'data/manager_info.csv'))
    H = pd.read_csv(os.path.join(HERE, 'data/holdings.csv'), parse_dates=['quarter_end', 'filing_date'])
    F = pd.read_csv(os.path.join(HERE, 'data/filings.csv'), parse_dates=['quarter_end', 'filing_date'])
    ext = pd.read_parquet(os.path.join(HERE, 'external.parquet')).set_index('stock_id').loc[C.stock_id].reset_index()
    H = H[H.filing_date <= CUTOFF]; F = F[F.filing_date <= CUTOFF]       # the cutoff
    quarters = sorted(H.quarter_end.unique())
    P, Q = build(H, F, C, MI, ext, quarters)
    cols = [f'd{j}' for j in range(1, K + 1)]
    pd.DataFrame(Q, columns=cols).assign(stock_id=C.stock_id.values)[['stock_id'] + cols].to_csv(
        os.path.join(HERE, 'stocks.csv'), index=False, float_format='%.10g')
    pd.DataFrame(P, columns=cols).assign(manager_id=MI.manager_id.values)[['manager_id'] + cols].to_csv(
        os.path.join(HERE, 'managers.csv'), index=False, float_format='%.10g')
    print('wrote stocks.csv', Q.shape, 'managers.csv', P.shape)


if __name__ == '__main__':
    main()
