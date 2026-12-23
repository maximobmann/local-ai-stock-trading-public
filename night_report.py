"""Render a report from completed jobs only. No model selection here."""
from statistics import median
from night_data import read


def render(folder,state):
    plan=read(folder/"plan.json")
    results={job:read(folder/v["attempt"]/"result.json") for job,v in state["done"].items()}
    mode="Short verification" if plan["quick"] else "Overnight research"
    lines=[f"# {mode} · {folder.name}", "",
           f"**{state['status'].upper()}** · {len(results)} of {len(plan['queue'])} trials verified · {state['updated']}",
           "", "Local practice only. No model was deployed. No account was connected.",
           "", f"Active trial — {state['active'] or 'none'}", ""]
    if plan["quick"]:
        lines+=["This checks the pipeline with one seed and one neural epoch. It cannot qualify a model.", ""]
    if state["notes"] or state["errors"]:
        lines+=["## Run notes",""]+["- "+n for n in state["notes"]]+[
            f"- {k} — {v}" for k,v in state["errors"].items()]+[""]
    if "price-check" in results:
        check=results["price-check"]
        tag=check["tag"]
        lines+=["## Five-session price model", "", f"Locked before 2021–24 scoring — **{tag}**.", ""]
        if tag=="ridge":
            lines+=["No challenger passed every development check. The original ridge model remains the reference.", ""]
        lines+=["Median simulated net gains in dollars on $900 across five start offsets. Worst decline uses observed opens and closes. Costs are 0.10% per side on position changes with the same sizing rules for each strategy.", "",
                "| 2021–24 validation | Net | Double costs | One session late | Worst decline |",
                "| --- | ---: | ---: | ---: | ---: |"]
        for key,s in check["scores"].items():
            lines.append(f"| {key} | {s['ordinary']['net']:+.2f} | {s['double']['net']:+.2f} | {s['late']['net']:+.2f} | {s['ordinary']['worst']:.1%} |")
        s=check["scores"][tag]
        lines+=["",f"Rank correlation {s['rank']:.4f} with a 95% block bootstrap interval from {s['interval'][0]:.4f} to {s['interval'][1]:.4f}.",
                f"SPY held for comparison gained {check['spy']['profit_median']:.2f} dollars with {check['spy']['worst_fall']:.1%} worst open-price decline.", ""]
        if tag!="ridge":
            dev=results["price-"+tag]["scores"]
            wins=sum(item[tag]["rank_years"][year]>item["ridge"]["rank_years"][year]
                     for item in [dev,check["scores"]] for year in item[tag]["rank_years"])
            lines.append(f"Beat ridge on daily ranking in {wins} of 10 annual folds. The project target is at least 7.")
        if s["ordinary"]["worst"]>=.30:
            lines.append("Disqualified by the 30% drawdown limit.")
        if s["ordinary"]["net"]<=check["scores"]["equal"]["ordinary"]["net"]:
            lines.append("The price model did not improve on equal starting weights.")
        lines+=["", "The basket includes five stocks and nine funds. These years have been examined previously. The simulation omits intraday extremes, operating costs and live execution. No 2025 or later prices were used.", ""]
    dev=[v for k,v in results.items() if k.startswith("price-") and k!="price-check"]
    if dev:
        lines+=["### Earlier price comparisons","", "| 2015–20 | Rank | Median net | Worst decline |","| --- | ---: | ---: | ---: |"]
        for item in dev:
            tag=item["tag"]
            s=item["scores"][tag]
            lines.append(f"| {tag} | {s['rank']:.4f} | {s['ordinary']['net']:+.2f} | {s['ordinary']['worst']:.1%} |")
        lines+=[""]
    guides=results.get("guide",{}).get("scores",{}).copy()
    neural=[k for k in results if k.startswith("reader-")]
    for k in neural:
        guides[k]=results[k]["scores"]
    if guides:
        reviewed=next(results[k]["reviewed"] for k in results if k=="guide" or k in neural)
        lines+=["## Management guidance", "", f"{reviewed} of 393 passages have imported confirmations. Unconfirmed labels remain provisional.",
                "", "Training uses 194 SEC passages through 2020. Stop decisions use 2021 only. Macro F1 weights each represented class equally. The separate 17 examples were deliberately selected for explicit cuts and withdrawals.",
                "", "| Reader | 2021 F1 | 2022 F1 | 2022 correct | Cuts | Withdrawals |",
                "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for k,v in guides.items():
            a,b,c=v["dev"],v["later"],v["rare"]
            def hits(name):
                cls=c["classes"][name]
                return f"{round(cls['recall']*cls['n'])}/{cls['n']}"
            lines.append(f"| {k} | {a['f1']:.3f} | {b['f1']:.3f} | {b['correct']}/{b['n']} | {hits('cut')} | {hits('withdrawn')} |")
        lines.append("")
        if len(neural)==3:
            med=median(guides[k]["later"]["f1"] for k in neural)
            lines.append(f"The three neural seeds had median 2022 macro F1 of {med:.3f}.")
            if "cues" in guides and med<=guides["cues"]["later"]["f1"]:
                lines.append("The simpler cue model matched or beat the median neural score.")
        for k in neural:
            v=results[k]
            unit="epoch" if len(v["curve"])==1 else "epochs"
            lines.append(f"- {k} used {v['hardware']}, finished {len(v['curve'])} {unit} and retained epoch {v['best_epoch']}.")
        lines+=["", "The 2022 data was used in previous studies. The 2023–24 filing test stays reserved. These are passage-level classification scores, not return forecasts.", ""]
    lines+=["## Verified checkpoints",""]
    for k,v in state["done"].items():
        lines.append(f"- {k} · [{v['attempt']}]({v['attempt']}/result.json)")
    lines+=["","Each directory contains the model, its validation results and worker log. File hashes are recorded in state.json. Failed attempts are logged separately.",""]
    return "\n".join(lines)
