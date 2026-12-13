"""Measure and plot 6-DoF ballistic & angular-momentum projection ablation on L2."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import mujoco
import numpy as np

import common
from anyflip.mimic.scripts import export_motions as em


def _com_and_angmom(model, data, t, p, q, j, names, t0, t1, margin=0.02):
    qidx = np.array([model.joint(n).qposadr[0] for n in names])
    vidx = np.array([model.joint(n).dofadr[0] for n in names])
    ql = em._lift_quats(q)
    dp = np.gradient(p, t, axis=0)
    dq = np.gradient(j, t, axis=0)
    dql = np.gradient(ql, t, axis=0)
    com = np.zeros((len(t), 3))
    L = np.zeros((len(t), 3))
    for k in range(len(t)):
        data.qpos[:] = 0
        data.qvel[:] = 0
        data.qpos[:3] = p[k]
        data.qpos[3:7] = q[k]
        data.qpos[qidx] = j[k]
        data.qvel[:3] = dp[k]
        qc = np.array([q[k, 0], -q[k, 1], -q[k, 2], -q[k, 3]])
        om_w = 2.0 * em._qmul(dql[k], qc)[1:]
        data.qvel[3:6] = em.quat_to_mat(q[k]).T @ om_w
        data.qvel[vidx] = dq[k]
        mujoco.mj_forward(model, data)
        mujoco.mj_subtreeVel(model, data)
        com[k] = data.subtree_com[0]
        L[k] = data.subtree_angmom[0]
    fl = (t >= t0 + margin) & (t <= t1 - margin)
    return fl, com, L


def _angmom_drift_deg(L_sub):
    L0 = L_sub[0] / (np.linalg.norm(L_sub[0]) + 1e-12)
    Ln = L_sub / (np.linalg.norm(L_sub, axis=1, keepdims=True) + 1e-12)
    return np.degrees(np.arccos(np.clip(Ln @ L0, -1.0, 1.0)))


def _ol_flight_errors(model, data, cfg, t, p, q, j, names, t0, t1):
    qidx = np.array([model.joint(n).qposadr[0] for n in names])
    vidx = np.array([model.joint(n).dofadr[0] for n in names])
    ql = em._lift_quats(q)
    dp = np.gradient(p, t, axis=0)
    dq = np.gradient(j, t, axis=0)
    dql = np.gradient(ql, t, axis=0)
    k0 = int(np.searchsorted(t, t0 + 0.01, side='left'))
    k1 = int(np.searchsorted(t, t1 - 0.01, side='right')) - 1
    kp = np.array([cfg['pd'][n]['kp'] for n in names])
    kd = np.array([cfg['pd'][n]['kd'] for n in names])

    # Precompute reference CoM height at each flight sample
    ref_cz = np.zeros(k1 - k0 + 1)
    for ii, k in enumerate(range(k0, k1 + 1)):
        data.qpos[:] = 0
        data.qpos[:3] = p[k]
        data.qpos[3:7] = q[k]
        data.qpos[qidx] = j[k]
        mujoco.mj_forward(model, data)
        ref_cz[ii] = float(data.subtree_com[0, 2])

    # Initialize free-flying state at takeoff k0 and roll forward open-loop
    data.qpos[:] = 0
    data.qvel[:] = 0
    data.qpos[:3] = p[k0]
    data.qpos[3:7] = q[k0]
    data.qpos[qidx] = j[k0]
    data.qvel[:3] = dp[k0]
    qc = np.array([q[k0, 0], -q[k0, 1], -q[k0, 2], -q[k0, 3]])
    om_w = 2.0 * em._qmul(dql[k0], qc)[1:]
    data.qvel[3:6] = em.quat_to_mat(q[k0]).T @ om_w
    data.qvel[vidx] = dq[k0]
    mujoco.mj_forward(model, data)

    z_errs, ori_errs = [], []
    base_id = model.body(cfg.get('base_link', 'BASE_LINK')).id
    for ii, k in enumerate(range(k0, k1 + 1)):
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        R_sim = data.xmat[base_id].reshape(3, 3)
        R_ref = em.quat_to_mat(q[k])
        ori_errs.append(np.degrees(np.arccos(np.clip((np.trace(R_sim.T @ R_ref) - 1.0) / 2.0, -1.0, 1.0))))
        z_errs.append(abs(float(data.subtree_com[0, 2]) - ref_cz[ii]))
        if k < k1:
            n_sub = 4
            model.opt.timestep = float(t[k + 1] - t[k]) / n_sub
            for _ in range(n_sub):
                data.qfrc_applied[:] = 0
                data.qfrc_applied[vidx] = kp * (j[k + 1] - data.qpos[qidx]) + kd * (dq[k + 1] - data.qvel[vidx])
                mujoco.mj_step(model, data)
    return 100.0 * max(z_errs), max(ori_errs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--to-dir', type=Path, default=Path('outputs/l2_to18'))
    ap.add_argument('--cfg', type=Path, default=Path('anyflip/configs/l2.json'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()

    from anyflip import load_spec
    cfg = load_spec(a.cfg)
    model = em._load_mj_model(cfg)
    data = mujoco.MjData(model)

    raw_az, lin_az, prj_az = [], [], []
    raw_z, lin_z, prj_z = [], [], []
    twist_clips = ['H2Q_back270_twist180_approx', 'Q2Q_front360_twist180_approx', 'F2Q_front270_twist180_approx']
    twist_traces = {}
    az_demo = None

    for d_dir in sorted(a.to_dir.iterdir()):
        npz_p = d_dir / 'dense.npz'
        if not npz_p.exists():
            continue
        d = np.load(npz_p)
        if 'takeoff_t' not in d.files:
            continue
        t0, t1 = float(d['takeoff_t']), float(d['touchdown_t'])
        if t1 - t0 < 0.05:
            continue
        t, p, q, j = d['time_s'], d['root_position'], d['root_quaternion_wxyz'], d['joint_position']
        names = [str(x) for x in d['joint_names']]
        tl, pl, ql = em._ballistic_project(t, p, q, j, names, t0, t1, model, g=9.81, angular=False)
        tp, pp, qp = em._ballistic_project(t, p, q, j, names, t0, t1, model, g=9.81, angular=True)
        t1l = t1 + (tl[-1] - t[-1])
        t1p = t1 + (tp[-1] - t[-1])

        fl_r, com_r, L_r = _com_and_angmom(model, data, t, p, q, j, names, t0, t1)
        fl_l, com_l, L_l = _com_and_angmom(model, data, tl, pl, ql, j, names, t0, t1l)
        fl_p, com_p, L_p = _com_and_angmom(model, data, tp, pp, qp, j, names, t0, t1p)

        tr, cz_r = t[fl_r], com_r[fl_r, 2]
        ts_l, cz_l = tl[fl_l], com_l[fl_l, 2]
        tf, cz_p = tp[fl_p], com_p[fl_p, 2]
        az_r = np.diff(cz_r, 2) / (np.diff(tr)[1:] * np.diff(tr)[:-1])
        az_l = np.diff(cz_l, 2) / (np.diff(ts_l)[1:] * np.diff(ts_l)[:-1])
        az_p = np.diff(cz_p, 2) / (np.diff(tf)[1:] * np.diff(tf)[:-1])
        raw_az.append(float(np.max(np.abs(az_r + 9.81))))
        lin_az.append(float(np.max(np.abs(az_l + 9.81))))
        prj_az.append(float(np.max(np.abs(az_p + 9.81))))

        zr, orir = _ol_flight_errors(model, data, cfg, t, p, q, j, names, t0, t1)
        zl, oril = _ol_flight_errors(model, data, cfg, tl, pl, ql, j, names, t0, t1l)
        zp, orip = _ol_flight_errors(model, data, cfg, tp, pp, qp, j, names, t0, t1p)
        raw_z.append(zr)
        lin_z.append(zl)
        prj_z.append(zp)

        if d_dir.name == 'F2Q_back810':
            az_demo = ((tr[1:-1] - t0) / (t1 - t0), az_r, (tf[1:-1] - t0) / (t1p - t0), az_p)
        if d_dir.name in twist_clips:
            dr_raw = _angmom_drift_deg(L_r[fl_r])
            dr_lin = _angmom_drift_deg(L_l[fl_l])
            dr_prj = _angmom_drift_deg(L_p[fl_p])
            twist_traces[d_dir.name] = dict(
                tau_r=(tr - t0) / (t1 - t0),
                dr_r=dr_raw,
                dr_l=dr_lin,
                tau_p=(tf - t0) / (t1p - t0),
                dr_p=dr_prj,
                ori_raw=orir,
                ori_lin=oril,
                ori_prj=orip,
            )

    raw_az, lin_az, prj_az = np.array(raw_az), np.array(lin_az), np.array(prj_az)
    raw_z, lin_z, prj_z = np.array(raw_z), np.array(lin_z), np.array(prj_z)

    # Also measure high-DoF cross-morphology SU(2)-triggered flight (G1) alongside L2 twist for Panel (b)
    su2_demos = []
    for rname, clip_id, label, ls in (
        ('g1', 'all42stand_front270_twist180', 'G1 front270+tw180', '-'),
        ('l2', 'H2Q_back270_twist180_approx', 'L2 back270+tw180', '--'),
    ):
        dp_clip = ROOT / f'outputs/anyflip/to/{rname}/{clip_id}/dense.npz'
        cfg_p = ROOT / f'anyflip/configs/{rname}.json'
        if not (dp_clip.is_file() and cfg_p.is_file()):
            continue
        rcfg = load_spec(cfg_p)
        rm = em._load_mj_model(rcfg)
        rd = mujoco.MjData(rm)
        dz = np.load(dp_clip, allow_pickle=True)
        rt0, rt1 = float(dz['takeoff_t']), float(dz['touchdown_t'])
        rt, rp, rq, rj = dz['time_s'], dz['root_position'], dz['root_quaternion_wxyz'], dz['joint_position']
        rnames = [str(x) for x in dz['joint_names']]
        rtp, rpp, rqp = em._ballistic_project(rt, rp, rq, rj, rnames, rt0, rt1, rm, g=9.81, angular=True)
        rt1p = rt1 + (rtp[-1] - rt[-1])
        rfl_r, _, rL_r = _com_and_angmom(rm, rd, rt, rp, rq, rj, rnames, rt0, rt1)
        rfl_p, _, rL_p = _com_and_angmom(rm, rd, rtp, rpp, rqp, rj, rnames, rt0, rt1p)
        su2_demos.append(dict(
            label=label, ls=ls,
            tau_r=(rt[rfl_r] - rt0) / (rt1 - rt0), dr_r=_angmom_drift_deg(rL_r[rfl_r]),
            tau_p=(rtp[rfl_p] - rt0) / (rt1p - rt0), dr_p=_angmom_drift_deg(rL_p[rfl_p]),
        ))

    common.setup_mpl()
    C = common.C
    fig, axes = plt.subplots(
        1, 3, figsize=(7.16, 1.46),
        gridspec_kw=dict(left=0.062, right=0.992, top=0.84, bottom=0.25, wspace=0.28),
    )

    # Panel (a): Vertical CoM acceleration in flight
    ax0 = axes[0]
    if az_demo is not None:
        tau_r, azr, tau_p, azp = az_demo
        ax0.plot(tau_r, azr, color=C['v3'], lw=1.1, label='Raw Stage-1 TO')
        ax0.plot(tau_p, azp, color=C['v0'], lw=1.25, label='6-DoF projected')
    ax0.axhline(-9.81, color=C['grey'], ls='--', lw=0.8, label=r'$-g = -9.81\;\mathrm{m/s^2}$')
    ax0.set_xlim(0.0, 1.0)
    ax0.set_xlabel(r'normalized flight phase $\tau$', fontsize=6.8)
    ax0.set_ylabel(r'CoM $\ddot{c}_z$ [$\mathrm{m/s^2}$]', fontsize=6.8)
    ax0.set_title('(a) Ballistic CoM accel. (L2 F2Q_back810)', fontsize=7.0, pad=4)
    ax0.tick_params(labelsize=6.2)
    ax0.legend(loc='upper right', frameon=False, fontsize=5.8, handlelength=1.2)

    # Panel (b): Angular momentum axis drift on SU(2)-triggered high-DoF flight vs 7-pt-conditioned L2
    ax1 = axes[1]
    for idx_d, sd in enumerate(su2_demos):
        ax1.plot(sd['tau_r'], sd['dr_r'], color=C['v3'], ls=sd['ls'], lw=1.15, label=f"Raw ({sd['label']})")
        ax1.plot(sd['tau_p'], sd['dr_p'], color=C['v0'], ls=sd['ls'], lw=1.25,
                 label='6-DoF SU(2) projected' if idx_d == 0 else None)
    ax1.axhline(35.0, color=C['grey'], ls=':', lw=0.75)
    ax1.text(0.98, 36.2, r'$35^\circ$ trigger', ha='right', va='bottom', fontsize=5.6, color=C['grey'])
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-2, 50)
    ax1.set_xlabel(r'normalized flight phase $\tau$', fontsize=6.8)
    ax1.set_ylabel(r'$\angle(\mathbf{L}_{\mathrm{com}}(\tau), \mathbf{L}_0)$ [deg]', fontsize=6.8)
    ax1.set_title(r'(b) Free-flight $\mathbf{L}_{\mathrm{com}}$ SU(2) conservation', fontsize=7.0, pad=4)
    ax1.tick_params(labelsize=6.2)
    ax1.legend(loc='upper left', frameon=False, fontsize=5.4, handlelength=1.2)

    # Panel (c): Open-loop flight z_max CDF
    ax2 = axes[2]
    ys = np.arange(1, len(raw_z) + 1) / len(raw_z)
    ax2.step(np.sort(raw_z), ys, where='post', color=C['v3'], lw=1.15,
             label=f'Raw ({(raw_z > 10).sum()}/{len(raw_z)} $>$10 cm)')
    ax2.step(np.sort(lin_z), ys, where='post', color=C['as2'], ls='-.', lw=1.1,
             label=f'Lin. CoM ({(lin_z > 10).sum()}/{len(lin_z)} $>$10 cm)')
    ax2.step(np.sort(prj_z), ys, where='post', color=C['v0'], lw=1.25,
             label=f'6-DoF ({(prj_z > 10).sum()}/{len(prj_z)} $>$10 cm)')
    ax2.axvline(10.0, color=C['grey'], ls='--', lw=0.8)
    ax2.text(11.8, 0.72, '10 cm\nstrict', fontsize=5.4, color=C['grey'], va='center', ha='left')
    ax2.set_xscale('log')
    ax2.set_xlim(0.25, 250.0)
    ax2.set_ylim(0, 1.04)
    ax2.set_xlabel('open-loop flight CoM height err. [cm]', fontsize=6.8)
    ax2.set_ylabel('fraction of 98 flights', fontsize=6.8)
    ax2.set_title('(c) Open-loop L2 flight height CDF', fontsize=7.0, pad=4)
    ax2.tick_params(labelsize=6.2)
    ax2.legend(loc='lower right', frameon=False, fontsize=5.4, handlelength=1.15)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)

    h = twist_traces['H2Q_back270_twist180_approx']
    qtr = twist_traces['Q2Q_front360_twist180_approx']
    ftr = twist_traces['F2Q_front270_twist180_approx']
    su2_g1_raw = su2_demos[0]['dr_r'].max() if len(su2_demos) > 0 else 0.0
    su2_g1_prj = su2_demos[0]['dr_p'].max() if len(su2_demos) > 0 else 0.0
    su2_t2_raw = su2_demos[1]['dr_r'].max() if len(su2_demos) > 1 else 0.0
    su2_t2_prj = su2_demos[1]['dr_p'].max() if len(su2_demos) > 1 else 0.0
    def sci_tex(val):
        coeff, exp = f'{val:.1e}'.split('e')
        return rf'{coeff}\times 10^{{{int(exp)}}}'
    macros = [
        '% generated by fig_projection.py',
        rf'\newcommand{{\projNflight}}{{{len(raw_z)}}}',
        rf'\newcommand{{\projAzRawMed}}{{{np.median(raw_az):.2f}}}',
        rf'\newcommand{{\projAzRawPninety}}{{{np.percentile(raw_az, 90):.2f}}}',
        rf'\newcommand{{\projAzRawMax}}{{{raw_az.max():.2f}}}',
        rf'\newcommand{{\projAzLinMax}}{{{sci_tex(lin_az.max())}}}',
        rf'\newcommand{{\projAzPrjMax}}{{{sci_tex(prj_az.max())}}}',
        rf'\newcommand{{\projSuTwoTraw}}{{{su2_t2_raw:.1f}}}',
        rf'\newcommand{{\projSuTwoTprj}}{{{su2_t2_prj:.1f}}}',
        rf'\newcommand{{\projSuTwoGraw}}{{{su2_g1_raw:.1f}}}',
        rf'\newcommand{{\projSuTwoGprj}}{{{su2_g1_prj:.1f}}}',
        rf'\newcommand{{\projTwistHraw}}{{{h["dr_r"].max():.1f}}}',
        rf'\newcommand{{\projTwistHlin}}{{{h["dr_l"].max():.1f}}}',
        rf'\newcommand{{\projTwistHprj}}{{{h["dr_p"].max():.1f}}}',
        rf'\newcommand{{\projTwistQraw}}{{{qtr["dr_r"].max():.1f}}}',
        rf'\newcommand{{\projTwistQlin}}{{{qtr["dr_l"].max():.1f}}}',
        rf'\newcommand{{\projTwistQprj}}{{{qtr["dr_p"].max():.1f}}}',
        rf'\newcommand{{\projTwistFraw}}{{{ftr["dr_r"].max():.1f}}}',
        rf'\newcommand{{\projTwistFlin}}{{{ftr["dr_l"].max():.1f}}}',
        rf'\newcommand{{\projTwistFprj}}{{{ftr["dr_p"].max():.1f}}}',
        rf'\newcommand{{\projTwistRawMax}}{{{max(h["dr_r"].max(), qtr["dr_r"].max(), ftr["dr_r"].max()):.1f}}}',
        rf'\newcommand{{\projTwistLinMax}}{{{max(h["dr_l"].max(), qtr["dr_l"].max(), ftr["dr_l"].max()):.1f}}}',
        rf'\newcommand{{\projTwistPrjMax}}{{{max(h["dr_p"].max(), qtr["dr_p"].max(), ftr["dr_p"].max()):.1f}}}',
        rf'\newcommand{{\projTwistOlOriRawMax}}{{{max(h["ori_raw"], qtr["ori_raw"], ftr["ori_raw"]):.1f}}}',
        rf'\newcommand{{\projTwistOlOriLinMax}}{{{max(h["ori_lin"], qtr["ori_lin"], ftr["ori_lin"]):.1f}}}',
        rf'\newcommand{{\projTwistOlOriPrjMax}}{{{max(h["ori_prj"], qtr["ori_prj"], ftr["ori_prj"]):.1f}}}',
        rf'\newcommand{{\projOlZRawMed}}{{{np.median(raw_z):.2f}}}',
        rf'\newcommand{{\projOlZRawPninety}}{{{np.percentile(raw_z, 90):.2f}}}',
        rf'\newcommand{{\projOlZRawMax}}{{{raw_z.max():.1f}}}',
        rf'\newcommand{{\projOlZRawOverTen}}{{{int((raw_z > 10.0).sum())}}}',
        rf'\newcommand{{\projOlZRawPass}}{{{int((raw_z <= 10.0).sum())}}}',
        rf'\newcommand{{\projOlZLinMed}}{{{np.median(lin_z):.2f}}}',
        rf'\newcommand{{\projOlZLinPninety}}{{{np.percentile(lin_z, 90):.2f}}}',
        rf'\newcommand{{\projOlZLinMax}}{{{lin_z.max():.1f}}}',
        rf'\newcommand{{\projOlZLinOverTen}}{{{int((lin_z > 10.0).sum())}}}',
        rf'\newcommand{{\projOlZPrjMed}}{{{np.median(prj_z):.2f}}}',
        rf'\newcommand{{\projOlZPrjPninety}}{{{np.percentile(prj_z, 90):.2f}}}',
        rf'\newcommand{{\projOlZPrjMax}}{{{prj_z.max():.2f}}}',
        rf'\newcommand{{\projOlZPrjOverTen}}{{{int((prj_z > 10.0).sum())}}}',
    ]
    (a.out.parent / 'numbers_proj.tex').write_text('\n'.join(macros) + '\n')


if __name__ == '__main__':
    main()
