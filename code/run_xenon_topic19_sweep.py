"""Predeclared 3 x 3 topic-19 mechanism/control sweep of the frozen model.

No model fitting, gain search, training, or edits to prior frozen results.
All power/absorption amplitudes are effective dimensionless model parameters,
not calibrated plant powers, rod positions, or operating recommendations.
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigvals
from scipy.signal import find_peaks

from xenon_axial_feedback import AxialFeedback, Parameters

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/route1_topic19_sweep_v1"
REPORT = ROOT / "research/topic_lock_20261015/physics_sweep.md"
POWERS = [1.2, 1.5, 1.8]
AMPLITUDES = [0.001, 0.003, 0.006]
R0, RMIN, RMAX, KP, KI = 0.006, 0.0, 0.016, 0.03, 0.0005
ENABLE, SAMPLE, STOP = 10.0, 0.5, 120.0
TIMES = np.arange(0, STOP + SAMPLE / 2, SAMPLE)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")


class Pulse:
    knots = np.array([0.0, 2.0, 3.0, 6.0, 7.0, STOP])

    def __init__(self, power, amplitude):
        self.power = power
        self.rods = np.array([R0, R0, R0 + amplitude, R0 + amplitude, R0, R0])

    def __call__(self, time):
        return self.power, float(np.interp(time, self.knots, self.rods))


def run(power, amplitude, mode, parameters, initial, reference, step):
    model = AxialFeedback(parameters)
    pulse = Pulse(power, amplitude)
    state = initial.copy()
    integral, rod_now = 0.0, R0
    states, fields, ks, rods, errors, saturated, targets = [], [], [], [], [], [], []
    for index, time in enumerate(TIMES):
        if time <= ENABLE:
            _, rod_now = pulse(time)
        phi, k = model.solve_flux(state, power, rod_now)
        error = float(model.axial_offset(phi) - reference)
        states.append(state.copy()); fields.append(phi); ks.append(k)
        rods.append(rod_now); errors.append(error)
        if index == len(TIMES) - 1:
            break
        right = TIMES[index + 1]
        if time < ENABLE:
            plan, next_rod, clipped = pulse, pulse(right)[1], False
        else:
            if mode == "pi":
                proposed = integral + error * SAMPLE
                raw = R0 + KP * error + KI * proposed
                if not ((raw > RMAX and error > 0) or (raw < RMIN and error < 0)):
                    integral = proposed
                raw = R0 + KP * error + KI * integral
                next_rod = float(np.clip(raw, RMIN, RMAX))
                clipped = bool(raw < RMIN or raw > RMAX)
            else:
                next_rod, clipped = R0, False
            def plan(at, left=time, right=right, start=rod_now, end=next_rod):
                return power, start + (end - start) * np.clip((at-left)/(right-left), 0, 1)
        saturated.append(clipped); targets.append(next_rod)
        state = model.integrate(state, [time, right], plan, max_step=step)["state"][-1]
        rod_now = next_rod
    record = dict(time_h=TIMES, state=np.array(states), phi=np.array(fields), k=np.array(ks),
                  rod=np.array(rods), error_AO=np.array(errors), command_saturated=np.array(saturated),
                  target_commands=np.array(targets))
    return record, model.statistics()


def peaks(time, values):
    # Fixed minimum prominence 0.001 pp and spacing 10h remove numerical noise
    # and controller sample-to-sample zigzags; never chosen from the results.
    indices, _ = find_peaks(values, prominence=1e-5, distance=20)
    indices = indices[(time[indices] > ENABLE) & (time[indices] < STOP)
                      & (values[indices] > 1e-5)]
    t, a = time[indices], values[indices]
    slope = float(np.polyfit(t, np.log(a), 1)[0]) if len(t) >= 3 else None
    return dict(peak_times_h=t.tolist(), peak_excursions_pp=(100*a).tolist(),
                intervals_h=np.diff(t).tolist(), count=len(t),
                mean_interval_h=float(np.mean(np.diff(t))) if len(t) >= 2 else None,
                fitted_log_envelope_rate_per_h=slope,
                log_fit_scope="Only positive excursions of the stated sign; at least 3 peaks for log fit. Nonlinear finite-run diagnostic, not a linear eigenvalue.")


def metrics(record, reference):
    time, error = record["time_h"], record["error_AO"]
    result = dict(reference_AO_percent=100*reference)
    for name, left in [("after_10h", 10), ("late_24_120h", 24), ("late_72_120h", 72)]:
        e = error[time >= left]
        result[name] = dict(rms_excursion_pp=float(100*np.sqrt(np.mean(e**2))),
                            max_abs_excursion_pp=float(100*np.max(abs(e))),
                            peak_to_peak_pp=float(100*np.ptp(e)))
    active = time >= ENABLE
    command_active = time[:-1] >= ENABLE
    result.update(
        positive_peaks=peaks(time, error), negative_peaks=peaks(time, -error),
        saturation_fraction=float(np.mean(record["command_saturated"][command_active])),
        absorption_min=float(np.min(record["rod"][active])), absorption_max=float(np.max(record["rod"][active])),
        cumulative_absorption_action=float(np.sum(abs(np.diff(record["rod"][active])))),
        integral_abs_absorption_deviation_h=float(np.trapezoid(abs(record["rod"][active]-R0),time[active])),
        min_state=float(record["state"].min()), min_flux=float(record["phi"].min()),
    )
    return result


def local_modes(power, parameters):
    model = AxialFeedback(parameters)
    state = model.equilibrium(power, 0.0)
    n, half = parameters.n, parameters.n//2
    odd = np.zeros((2*n, 2*half))
    for f in range(2):
        for j in range(half):
            odd[f*n+j, f*half+j] = 1/np.sqrt(2)
            odd[f*n+n-1-j, f*half+j] = -1/np.sqrt(2)
    def matrix(step):
        jac = np.empty((2*n, 2*n))
        for j in range(2*n):
            h = step * max(0.1, abs(state[j]))
            plus, minus = state.copy(), state.copy()
            plus[j] += h; minus[j] -= h
            jac[:,j] = (model.rhs(0, plus, lambda t:(power,0.0))
                         - model.rhs(0, minus, lambda t:(power,0.0)))/(2*h)
        return odd.T @ jac @ odd
    values = eigvals(matrix(1e-5))
    value = values[np.argmax(values.real)]
    value = value.conjugate() if value.imag < 0 else value
    fine = eigvals(matrix(5e-6))
    return dict(power=power, relative_reference_power=power/1.5, absorption=0,
                growth_rate_per_h=float(value.real), angular_frequency_per_h=float(value.imag),
                period_h=float(2*np.pi/abs(value.imag)) if abs(value.imag)>1e-8 else None,
                amplitude_e_folding_h=float(1/abs(value.real)) if abs(value.real)>1e-10 else None,
                trend="growth" if value.real>0 else "decay",
                fd_halving_eigenvalue_difference=float(np.min(abs(fine-value))),
                scope="Symmetric zero-absorption equilibrium; distinct from nonzero-absorption pulse experiment reference.")


def plots(summary, records):
    fig, axes = plt.subplots(3, 3, figsize=(12, 9), sharex=True, dpi=170)
    for row, power in enumerate(POWERS):
        for col, amplitude in enumerate(AMPLITUDES):
            key = f"p{row}_a{col}"
            ax = axes[row,col]
            for mode, label in [("open","Fixed absorption"),("pi","Fixed-gain PI")]:
                record = records[key][mode]
                ax.plot(TIMES,100*record["error_AO"],label=label,lw=1.2)
            ax.axvline(ENABLE,color="gray",ls="--",lw=.7)
            ax.axhline(0,color="gray",lw=.6)
            ax.set_title(f"P / 1.5 = {power/1.5:.1f}, pulse = {amplitude:.3f}")
            ax.grid(alpha=.2)
            if col==0: ax.set_ylabel("AO excursion (pp)")
            if row==2: ax.set_xlabel("Time (h)")
    axes[0,0].legend(fontsize=8)
    fig.suptitle("All 9 predeclared conditions: reference = each biased equilibrium", y=1.005)
    fig.tight_layout(); fig.savefig(OUT/"all_conditions.png",bbox_inches="tight"); plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(12,3.7),dpi=170)
    linear=summary["local_linear_modes"]
    x=np.array(POWERS)/1.5
    axes[0].plot(x,[m["growth_rate_per_h"] for m in linear],"o-")
    axes[0].axhline(0,color="gray",lw=.8)
    axes[0].set(xlabel="Mean flux / 1.5",ylabel="Local odd-mode growth rate (1/h)",title="Symmetric equilibrium, u = 0")
    axes[1].plot(x,[m["period_h"] for m in linear],"o-",label="Local symmetric mode")
    for col,amp in enumerate(AMPLITUDES):
        y=[summary["conditions"][f"p{row}_a{col}"]["results"]["open"]["positive_peaks"]["mean_interval_h"] for row in range(3)]
        axes[1].plot(x,y,"o--",label=f"Pulse {amp:.3f}; biased eq.")
    axes[1].set(xlabel="Mean flux / 1.5",ylabel="Period / peak interval (h)",title="Different reference equilibria")
    axes[1].legend(fontsize=6)
    ratios=np.array([[summary["conditions"][f"p{i}_a{j}"]["pi_to_open_late_rms_ratio"] for j in range(3)] for i in range(3)])
    im=axes[2].imshow(ratios,origin="lower",aspect="auto",vmin=0,vmax=max(1,float(ratios.max())),cmap="viridis")
    axes[2].set_xticks(range(3),[f"{a:.3f}" for a in AMPLITUDES]); axes[2].set_yticks(range(3),[f"{p/1.5:.1f}" for p in POWERS])
    axes[2].set(xlabel="Absorption pulse amplitude",ylabel="Mean flux / 1.5",title="PI / open RMS, 24-120 h")
    for i in range(3):
        for j in range(3):axes[2].text(j,i,f"{ratios[i,j]:.3f}",ha="center",va="center",color="white" if ratios[i,j]<.5 else "black")
    fig.colorbar(im,ax=axes[2],fraction=.045)
    for ax in axes[:2]:ax.grid(alpha=.25)
    fig.tight_layout();fig.savefig(OUT/"stability_and_control.png");plt.close(fig)
    # Representative picked by grid center, not outcomes.
    record=records["p1_a1"]["open"]
    model=AxialFeedback()
    fig,axes=plt.subplots(2,1,figsize=(9,6),sharex=True,dpi=170)
    axes[0].plot(TIMES,100*record["error_AO"],label="Power AO excursion")
    for index,label in [(0,"Iodine spatial imbalance"),(1,"Xenon spatial imbalance")]:
        y=model.axial_offset(record["state"][:,index*79:(index+1)*79])
        axes[0].plot(TIMES,100*(y-y[0]),label=label+" excursion")
    axes[1].plot(TIMES,record["rod"],label="Fixed absorption after pulse")
    axes[1].plot(TIMES,records["p1_a1"]["pi"]["rod"],label="PI absorption")
    axes[0].set_ylabel("Top-bottom imbalance excursion (pp)")
    axes[1].set(xlabel="Time (h)",ylabel="Effective upper absorption")
    for ax in axes:ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle("Preselected center condition: delayed inventories and control action")
    fig.tight_layout();fig.savefig(OUT/"memory_and_actuation.png");plt.close(fig)


def report(summary):
    lines=["# 第19题：九组预先规定的氙振荡与抑制试验", "", "日期：2026-10-15。结果全部实际运行；这轮不训练网络，也没有根据结果搜索控制增益。", "",
           "## 这次补上什么", "", "第19题要求研究原因、振幅、周期和抑制。以前只有一个控制例子，不足以支撑规律性判断。这次把平均功率代理量和扰动幅度分开改变，比较九组相同初始状态、相同扰动的开环/PI运行。每条120小时。这里的功率是归一化通量，1.5只是项目参考值，0.8/1.0/1.2倍不是实际核电站的许可功率范围。", "",
           "## 事先固定的试验", "", "- 平均通量1.2、1.5、1.8；有效上部吸收脉冲幅度0.001、0.003、0.006，共9组。", "- 每组从自己的上部吸收0.006平衡开始；2—3h线性增加吸收，3—6h保持，6—7h线性回到0.006。脉冲连续但拐点处斜率不连续，积分在拐点切分。", "- 10h起一条保持吸收0.006，另一条用既定PI：Kp=0.03、Ki=0.0005/h，0.5h采样，下一采样点前线性执行命令，范围[0,0.016]，条件积分防饱和。每组AO参考都是自己的初始平衡AO，并非强制零偏移。", "- 主步长0.1h；事前指定最低功率/最小脉冲和最高功率/最大脉冲，两组各开环和PI共4条，用0.05h复核。", "- 不优化增益，不剔除不利结果，所有条件保留。协议在第一条运行前写入protocol.json并记录时间及源代码哈希。", "",
           "## 核心结果", "", "|相对功率|脉冲|开环24—120h AO均方根/pp|PI均方根/pp|PI/开环|开环正峰间隔/h|PI饱和比例|", "|---:|---:|---:|---:|---:|---|---:|"]
    for case in summary["conditions"].values():
        o,p=case["results"]["open"],case["results"]["pi"]
        intervals=", ".join(f"{v:.1f}" for v in o["positive_peaks"]["intervals_h"]) or "没有足够正峰"
        lines.append(f"|{case['power']/1.5:.1f}|{case['pulse_amplitude']:.3f}|{o['late_24_120h']['rms_excursion_pp']:.4f}|{p['late_24_120h']['rms_excursion_pp']:.4f}|{case['pi_to_open_late_rms_ratio']:.4f}|{intervals}|{100*p['saturation_fraction']:.1f}%|")
    lines += ["", "![全部九组](../../results/route1_topic19_sweep_v1/all_conditions.png)", "", "所有振幅都相对各自初始平衡AO；不是堆芯功率的百分比，也不是安全裕度。采样间隔0.5h，峰间隔没有比它更细的时间精度。PI样条间的细小波动保留，不能把采样控制的小摆动都解释成氙的固有周期。", "", "## 为什么会有几十小时的余振", "", "脉冲在7h结束；开环随后功率和吸收完全固定。如果同时冻结碘、氙库存，通量的准静态解立即回到原平衡，7h后的AO偏离最大值如下："]
    lines.append(f"**{summary['frozen_inventory_max_postpulse_excursion_pp']:.3e} pp**。恢复I/X演化后仍出现余振，说明此模型里记忆来自碘生成—衰变—氙积累和烧毁的延迟反馈。准静态模型本来就不描述瞬发中子秒级惯性，这个反事实检验的意义限于所写方程。")
    lines += ["", "![库存延迟](../../results/route1_topic19_sweep_v1/memory_and_actuation.png)", "", "## 周期和增长率分开看", "", "另外在三个功率的无棒、对称平衡附近做完整158维状态雅可比，再投影到轴向反对称子空间。正增长率表示微小偏斜会长大，负值表示缓慢衰减。它和有吸收偏置的脉冲实验不是同一个参考平衡，不能强行要求数值相等。", "", "|相对功率|局部奇模态周期/h|振幅增长率/(1/h)|趋势|差分步长减半的特征值变化|", "|---:|---:|---:|---|---:|"]
    for m in summary["local_linear_modes"]:
        lines.append(f"|{m['relative_reference_power']:.1f}|{m['period_h']:.4f}|{m['growth_rate_per_h']:.6f}|{'增长' if m['trend']=='growth' else '衰减'}|{m['fd_halving_eigenvalue_difference']:.2e}|")
    lines += ["", "![稳定性和控制](../../results/route1_topic19_sweep_v1/stability_and_control.png)", "", "summary.json另保留每一正峰/负峰的时间和幅度，以及至少三个峰时的对数包络拟合。非线性有限时间包络不是渐近特征值；峰不够时返回null，不凑周期。", "", "## 数值复核与边界", "", "|预定极端条件|策略|步长减半最大AO差/pp|最大状态相对L2差|", "|---|---|---:|---:|"]
    for c in summary["step_checks"]:
        lines.append(f"|{c['condition']}|{c['mode']}|{c['max_AO_difference_pp']:.3e}|{c['max_state_relative_L2']:.3e}|")
    lines += ["", f"步长验收全部通过：**{summary['step_checks_passed']}**（事前阈值0.01pp及1e−4状态相对L2）。所有成对试验10h之前状态逐点相同；最大差{summary['identical_precontrol_max_difference']:.3e}。冻结旧模型、旧数据、旧验收摘要的哈希未变化。", "", "这加强的是第19题的机制和数值证据，并未提供第二套独立物理求解器、真实堆芯卡或实验验证。来源是[Mercier等2020](https://doi.org/10.1051/epjn/2020009)的一群准静态有效模型，项目扩展和量纲边界沿用已验收版本。局部多普勒反馈不是完整热工水力；有效吸收不是校准控制棒深度；理想均匀临界补偿不是已建模硼系统。", "", "## 对选题定调的作用", "", "核工程报告现在可以沿一条线解释：空间偏斜如何留下碘氙记忆、为何扰动撤销仍振荡、功率与扰动怎样改变表现、固定物理反馈怎样抑制。AI报告的问题应建立在这条物理线上：有限且带误差的观测能否推断隐藏库存及未来AO的不确定性。不能因为九组控制有效就宣称需要神经网络；便宜而强的物理同化基线仍必须保留。", "", "复现：在项目目录运行 `.venv/Scripts/python.exe code/run_xenon_topic19_sweep.py`。已有summary.json时脚本拒绝覆盖；重做应使用新版本输出目录，不能覆盖已报告结果。原始场、每例指标、协议和哈希均在 `results/route1_topic19_sweep_v1/`。", ""]
    REPORT.parent.mkdir(parents=True,exist_ok=True)
    REPORT.write_text("\n".join(lines),encoding="utf8")


def main():
    if (OUT/"summary.json").exists():
        raise FileExistsError("Completed sweep exists; choose a new output version to rerun")
    OUT.mkdir(parents=True,exist_ok=True)
    started=perf_counter(); parameters=Parameters()
    protected=[ROOT/"code/xenon_axial_feedback.py",ROOT/"results/route1_execution_v1/dataset.npz",ROOT/"results/route1_execution_v1/quality_gate.json",ROOT/"results/route1_execution_v1/final_artifact_manifest.json"]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in protected}
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),power_values=POWERS,pulse_amplitudes=AMPLITUDES,
                  controls=dict(r0=R0,bounds=[RMIN,RMAX],kp=KP,ki_per_h=KI,enabled_from_h=ENABLE,sample_h=SAMPLE,linear_ramp_h=SAMPLE),
                  pulse=dict(knots=Pulse.knots.tolist(),relative_amplitudes=[0,0,1,1,0,0]),
                  stop_h=STOP,step_h=.1,output_step_h=SAMPLE,step_recheck=dict(conditions=["p0_a0","p2_a2"],modes=["open","pi"],step_h=.05,AO_tolerance_pp=.01,state_relative_L2_tolerance=1e-4),
                  peak_rule=dict(prominence_AO_fraction=1e-5,distance_h=10,require_after_h=ENABLE,minimum_log_fit_peak_count=3),
                  no_tuning=True,parameters=asdict(parameters),protected_hashes=hashes,script_sha256=digest(__file__),
                  scope="Effective model sensitivity range, not real plant rated-power envelope; deterministic noiseless control measurements")
    write_json(OUT/"protocol.json",protocol)
    print("PROTOCOL_WRITTEN "+digest(OUT/"protocol.json"),flush=True)
    summary=dict(protocol_sha256=digest(OUT/"protocol.json"),conditions={},local_linear_modes=[],step_checks=[])
    records={}; largest_prefix=0.; largest_frozen=0.
    for row,power in enumerate(POWERS):
        summary["local_linear_modes"].append(local_modes(power,parameters))
        initial_model=AxialFeedback(parameters)
        initial=initial_model.equilibrium(power,R0)
        reference=float(initial_model.axial_offset(initial_model.solve_flux(initial,power,R0)[0]))
        h=1e-5
        slope=float((initial_model.axial_offset(initial_model.solve_flux(initial,power,R0+h)[0])-initial_model.axial_offset(initial_model.solve_flux(initial,power,R0-h)[0]))/(2*h))
        if slope >= 0:raise RuntimeError("Fixed positive Kp sign invalid")
        for col,amplitude in enumerate(AMPLITUDES):
            key=f"p{row}_a{col}";records[key]={}
            case=dict(power=power,pulse_amplitude=amplitude,instantaneous_dAO_dabsorption=slope,results={},solver_statistics={})
            for mode in ["open","pi"]:
                record,stats=run(power,amplitude,mode,parameters,initial,reference,.1)
                records[key][mode]=record
                case["results"][mode]=metrics(record,reference);case["solver_statistics"][mode]=stats
                np.savez_compressed(OUT/f"{key}_{mode}.npz",**record)
            prefix=TIMES<=ENABLE
            diff=float(np.max(abs(records[key]["open"]["state"][prefix]-records[key]["pi"]["state"][prefix])))
            largest_prefix=max(largest_prefix,diff)
            frozen=np.array([initial_model.axial_offset(initial_model.solve_flux(initial,*Pulse(power,amplitude)(t))[0])-reference for t in TIMES])
            largest_frozen=max(largest_frozen,float(100*np.max(abs(frozen[TIMES>=7]))))
            np.savez_compressed(OUT/f"{key}_frozen_inventory.npz",time_h=TIMES,error_AO=frozen)
            case["identical_precontrol_state_max_difference"]=diff
            case["pi_to_open_late_rms_ratio"]=case["results"]["pi"]["late_24_120h"]["rms_excursion_pp"]/case["results"]["open"]["late_24_120h"]["rms_excursion_pp"]
            summary["conditions"][key]=case
            print(json.dumps(dict(condition=key,open_rms=case["results"]["open"]["late_24_120h"]["rms_excursion_pp"],pi_rms=case["results"]["pi"]["late_24_120h"]["rms_excursion_pp"],ratio=case["pi_to_open_late_rms_ratio"])),flush=True)
            if key in ["p0_a0","p2_a2"]:
                for mode in ["open","pi"]:
                    fine,_=run(power,amplitude,mode,parameters,initial,reference,.05)
                    base=records[key][mode]
                    ao=float(100*np.max(abs(fine["error_AO"]-base["error_AO"])))
                    state=float(np.max(np.linalg.norm(fine["state"]-base["state"],axis=1)/np.linalg.norm(fine["state"],axis=1)))
                    check=dict(condition=key,mode=mode,max_AO_difference_pp=ao,max_state_relative_L2=state,passed=ao<.01 and state<1e-4)
                    summary["step_checks"].append(check)
                    np.savez_compressed(OUT/f"{key}_{mode}_step005.npz",**fine)
                    print(json.dumps(dict(step_check=check)),flush=True)
    summary.update(step_checks_passed=all(c["passed"] for c in summary["step_checks"]),identical_precontrol_max_difference=largest_prefix,
                   frozen_inventory_max_postpulse_excursion_pp=largest_frozen,scope=protocol["scope"],runtime_s=perf_counter()-started)
    summary["protected_hashes_unchanged"] = all(digest(ROOT/p)==h for p,h in hashes.items())
    if not summary["protected_hashes_unchanged"]:raise RuntimeError("Frozen dependency changed during sweep")
    write_json(OUT/"summary.json",summary)
    plots(summary,records);report(summary)
    paths=[p for p in OUT.iterdir() if p.is_file() and p.name!="manifest.json"]+[Path(__file__),REPORT]
    write_json(OUT/"manifest.json",dict(completed_utc=datetime.now(timezone.utc).isoformat(),sha256={str(p.relative_to(ROOT)):digest(p) for p in paths}))
    print(json.dumps(dict(done=True,runtime_s=summary["runtime_s"],step_checks_passed=summary["step_checks_passed"],protected_hashes_unchanged=summary["protected_hashes_unchanged"])),flush=True)


if __name__ == "__main__":
    main()
