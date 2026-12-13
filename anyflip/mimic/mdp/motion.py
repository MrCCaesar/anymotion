"""Reference motion library: 50 Hz clips with tracked-body FK and return-sampling bins."""
from __future__ import annotations
import glob, os
from typing import Callable
import numpy as np, torch
from anyflip.mimic.task import MotionArrays, RobotSpec
from .kinematics import Kinematics
from .rotations import mat_to_6d, mm3, mv3, quat_slerp, quat_to_mat, so3_log, yaw_mat

CONTROL_DT, BIN_FRAMES, GOAL_Q_OFFSET = 0.02, 50, 15

def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x); g[1:-1], g[0], g[-1] = (x[2:] - x[:-2]) / (2 * dt), (x[1] - x[0]) / dt, (x[-1] - x[-2]) / dt; return g

class MotionLib:
    def __init__(self, files: list[str], kin: Kinematics, device: str, load_motion: Callable[[str], MotionArrays]):
        names, ps, qs, js = [os.path.splitext(os.path.basename(f))[0] for f in files], [], [], []
        for f in files:
            p, quat, j, src_fps = load_motion(f)
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            T_src = p.shape[0]; n = int(np.floor((T_src - 1) / src_fps / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
            i0 = torch.clamp(t.floor().long(), max=T_src - 2); a = (t - i0.float()).clamp(0, 1)
            ps.append(p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]); js.append(j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None])
            qs.append(quat_slerp(quat[i0], quat[i0 + 1], a))
        self._build(names, ps, qs, js, kin, device)

    @classmethod
    def from_clips(cls, names: list[str], ps, qs, js, kin: Kinematics, device: str) -> MotionLib:
        self = cls.__new__(cls); self._build(names, ps, qs, js, kin, device); return self

    def _build(self, names: list[str], ps, qs, js, kin: Kinematics, device: str) -> None:
        self.device, self.names, self.num_j = device, names, js[0].shape[-1]; self._index([p.shape[0] for p in ps], device)
        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R, w = quat_to_mat(quat), torch.zeros_like(p)
            w[1:-1], w[0], w[-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT), so3_log(R[1] @ R[0].T) / CONTROL_DT, so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p); root_R.append(R); root_v.append(_gradient(p, CONTROL_DT)); root_w.append(w); jq.append(j); jqd.append(_gradient(j, CONTROL_DT))
        cat = lambda xs: torch.cat(xs).to(device)
        self.root_p, self.root_R, self.root_v, self.root_w, self.q, self.qd = cat(root_p), cat(root_R), cat(root_v), cat(root_w), cat(jq), cat(jqd)
        with torch.no_grad():
            chunks = [kin.forward(*(x[s : min(s + 65536, self.num_frames)] for x in (self.root_p, self.root_R, self.root_v, self.root_w, self.q, self.qd)))
                      for s in range(0, self.num_frames, 65536)]
            self.body_p, self.body_R, self.body_v, self.body_w = (torch.cat([c[i] for c in chunks]) for i in range(4))
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local, self.root_w_local, self.root_gz = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1), (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1), self.root_R[:, 2, 2]

    def _build_bins(self, nb: torch.Tensor, dev) -> None:
        bin_off = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), nb[:-1])), 0)
        bin_clip = torch.repeat_interleave(torch.arange(len(nb)), nb); self.bin_clip, self.num_bins = bin_clip.to(dev), int(nb.sum())
        self.bin_start = (self.clip_start.cpu()[bin_clip] + (torch.arange(self.num_bins) - bin_off[bin_clip]) * BIN_FRAMES).to(dev)
        cid = self.clip_id.cpu(); local = torch.arange(self.num_frames) - self.clip_start.cpu()[cid]
        self.frame_bin = (bin_off[cid] + torch.minimum(local // BIN_FRAMES, nb[cid] - 1)).to(dev)
        last = torch.ones_like(self.bin_clip, dtype=torch.bool); last[:-1] = self.bin_clip[1:] != self.bin_clip[:-1]
        ce = self.clip_end[self.bin_clip]; self.bin_end = torch.where(last, ce, torch.minimum(self.bin_start + BIN_FRAMES, ce))
        w = (self.bin_end - self.bin_start).clamp(min=0).float(); self.bin_w = w / w.sum().clamp(min=1e-12)

    def _index(self, lens: list[int], device: str) -> None:
        L = torch.tensor(lens, dtype=torch.long); self.clip_len, self.num_frames = L.to(device), int(L.sum())
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), L[:-1])), 0).to(device)
        self.clip_end, self.clip_id = self.clip_start + self.clip_len - 1, torch.repeat_interleave(torch.arange(len(lens)), L).to(device)
        self._build_bins((L + BIN_FRAMES - 1) // BIN_FRAMES, device)

    def merge_tail_bins(self, min_starts: int = BIN_FRAMES // 2) -> int:
        L = self.clip_len.cpu(); nb = (L + BIN_FRAMES - 1) // BIN_FRAMES
        merge = (nb > 1) & ((L - 1) - (nb - 1) * BIN_FRAMES < min_starts)
        self._build_bins(nb - merge.long(), self.clip_len.device); return int(merge.sum())

    def ref_bodies(self, f: torch.Tensor): return self.body_p[f], self.body_R[f], self.body_v[f], self.body_w[f]
    def ref_state(self, f: torch.Tensor): return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]

    @staticmethod
    def from_dir(path: str, robot: RobotSpec, kin: Kinematics, device: str) -> MotionLib:
        return MotionLib(sorted(glob.glob(os.path.join(path, robot.motion_glob))), kin, device, robot.load_motion)

    @staticmethod
    def load(robot: RobotSpec, kin: Kinematics, device: str, motion_dir: str | None = None, store: str = "full") -> MotionLib:
        cls = MotionLib if store == "full" else CompactMotionLib
        if store != "full": CompactMotionLib.STORE_DTYPE = {"fp32": torch.float32, "fp16": torch.float16}[store]
        return cls(sorted(glob.glob(os.path.join(motion_dir or robot.motion_dir, robot.motion_glob))), kin, device, robot.load_motion)

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        zs, vs = [], []
        with torch.no_grad():
            for a in range(0, self.num_frames, 1 << 20):
                bp, _, bv, _ = self.ref_bodies(torch.arange(a, min(a + (1 << 20), self.num_frames), device=self.device))
                zs.append(bp[:, feet, 2]); vs.append(bv[:, feet, :2].norm(dim=-1))
        z, vh = torch.cat(zs), torch.cat(vs); start, lens = self.clip_start.to(z.device).long(), self.clip_len.to(z.device).long()
        cid = torch.repeat_interleave(torch.arange(len(lens), device=z.device), lens)
        v, i = z.sort(dim=0); _, j = cid[i].sort(dim=0, stable=True); v = v.gather(0, j)
        pos = q * (lens - 1).to(z.dtype); lo, hi = pos.floor().long(), pos.ceil().long()
        w = (pos - lo).unsqueeze(1).expand(-1, z.shape[1]).contiguous()
        self.ref_contact = ((z < torch.lerp(v[start + lo], v[start + hi], w)[cid] + margin) & (vh < vmax)).float()

    def goal_dim(self, K: int) -> int: return K * (15 + 2 * self.num_j)
    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        return torch.minimum(f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device), self.clip_end[self.clip_id[f]].unsqueeze(-1))

    def _pack_goal(self, p0, R0, pf, Rf, v_loc, w_loc, qf, qdf) -> torch.Tensor:
        Ht = yaw_mat(R0).transpose(-1, -2).unsqueeze(1)
        return torch.cat((mv3(Ht, pf - p0.unsqueeze(1)), mat_to_6d(mm3(Ht, Rf)), v_loc, w_loc, qf, qdf * 0.1), -1).reshape(p0.shape[0], -1)

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        fut = self.future_frames(f, K)
        return self._pack_goal(self.root_p[f], self.root_R[f], self.root_p[fut], self.root_R[fut], self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut])

class _Lazy:
    def __init__(self, fn): self.fn = fn
    def __getitem__(self, f): return self.fn(f)

class CompactMotionLib(MotionLib):
    """Stores root pos (fp32) and quat/joints (STORE_DTYPE); computes velocities and FK on demand."""
    STORE_DTYPE = torch.float16

    def _build(self, names: list[str], ps, qs, js, kin: Kinematics, device: str) -> None:
        self.device, self.names, self.kin, self.num_j = device, names, kin, js[0].shape[-1]; self._index([p.shape[0] for p in ps], device)
        self._p = self.root_p = torch.cat(ps).float().to(device)
        self._quat, self._j = torch.cat(qs).to(dtype=self.STORE_DTYPE, device=device), torch.cat(js).to(dtype=self.STORE_DTYPE, device=device)
        self.root_R, self.q, self.root_gz = _Lazy(self._R), _Lazy(lambda f: self._j[f].float()), _Lazy(lambda f: self._R(f)[..., 2, 2])
        self.root_v, self.root_w, self.qd = (_Lazy(lambda f, k=k: self._vel(f)[k]) for k in range(3))
        self.root_v_local, self.root_w_local = (_Lazy(lambda f, k=k: self._local(f)[k]) for k in range(2))
        self.body_p, self.body_R, self.body_v, self.body_w = (_Lazy(lambda f, k=k: self.ref_bodies(f)[k]) for k in range(4))

    def _R(self, f): return quat_to_mat(self._quat[f].float())
    def _vel(self, f):
        c = self.clip_id[f]; fm, fp = torch.maximum(f - 1, self.clip_start[c]), torch.minimum(f + 1, self.clip_end[c])
        h = ((fp - fm).float() * CONTROL_DT).unsqueeze(-1)
        return (self._p[fp] - self._p[fm]) / h, so3_log(self._R(fp) @ self._R(fm).transpose(-1, -2)) / h, (self._j[fp].float() - self._j[fm].float()) / h

    def _local(self, f): v, w, _ = self._vel(f); Rt = self._R(f).transpose(-1, -2); return (Rt @ v.unsqueeze(-1)).squeeze(-1), (Rt @ w.unsqueeze(-1)).squeeze(-1)
    def ref_state(self, f: torch.Tensor): v, w, qd = self._vel(f); return self._p[f], self._R(f), v, w, self._j[f].float(), qd
    def ref_bodies(self, f: torch.Tensor): return self.kin.forward(*self.ref_state(f))
    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        pf, Rf, vf, wf, qf, qdf = self.ref_state(self.future_frames(f, K)); Rt = Rf.transpose(-1, -2)
        return self._pack_goal(self._p[f], self._R(f), pf, Rf, (Rt @ vf.unsqueeze(-1)).squeeze(-1), (Rt @ wf.unsqueeze(-1)).squeeze(-1), qf, qdf)
