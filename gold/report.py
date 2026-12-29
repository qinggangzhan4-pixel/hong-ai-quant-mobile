"""Create the mobile-readable status page from reconciled records only."""
from datetime import datetime, timedelta
from pathlib import Path

from .engine import validate
from .run import read, ACCOUNT, RECEIPT

STATUS = {"checked": "历史验证已完成，验证交易未入账", "blocked": "行情或核验受阻，本次未记账",
          "settled": "已结算", "closed": "本次休市", "unchanged": "已处理，无重复记账"}
SETUP = {"ma10_pullback": "均线回踩", "bbi_turn": "BBI 拐点", "asia_breakout": "亚盘突破"}
EXIT = {"gap_stop": "跳空止损", "stop": "止损", "target": "止盈", "time": "时段结束"}
HALT = {"week_limit": "本周风控暂停", "day_limit": "当日风控暂停",
        "loss_streak": "连续亏损暂停", "drawdown_pause": "回撤暂停"}


def china(t, key):
    d = datetime.fromisoformat(t["session"] + "T" + t[key]) + timedelta(hours=8)
    return d.strftime("%m-%d %H:%M")


def page(a, r):
    validate(a)
    lines = ["# 伦敦金模拟仓", "", f'**净值 ${a["equity"]:,.2f}**　·　累计盈亏 ${a["equity"]-a["initial_cash"]:+,.2f}　·　最大已实现回撤 {a["max_drawdown_pct"]:.2f}%',
             "", "按 XAU/USD 历史双边报价逐分钟模拟，金额为虚拟美元。日内平仓，不连接真实账户。",
             "", f'最近一次运行　{STATUS[r["status"]]}。', "",
             f'已结算至 {a["last_processed_session"] or "暂无"}　·　累计 {len(a["trades"])} 笔　·　{"回撤暂停" if a["paused"] else "空仓"}']
    if a["daily_records"]:
        lines += ["", "## 最近十个交易日", "", "|交易日（UTC）|交易|净盈亏|期末净值|",
                  "|---|---:|---:|---:|"]
        for x in a["daily_records"][-10:][::-1]:
            lines.append(f'|{x["session"]}|{x["trades"]}|{x["pnl"]:+,.2f}|{x["equity"]:,.2f}|')
        x = a["daily_records"][-1]
        lines += ["", f'最近交易日触发 {x["signals"]} 次，宏观过滤 {x["macro_vetoes"]} 次，成本或风险限制 {x["rejected"]} 次。']
        if x["halt"]:
            lines += ["", HALT[x["halt"]]]
    else:
        lines += ["", f'首个模拟交易日为 {a["first_session_utc"]}（UTC）。']
    if a["trades"]:
        lines += ["", "## 最近五笔交易", "", "以下时间均为北京时间，数量单位为金衡盎司。"]
        for t in a["trades"][-5:][::-1]:
            lines += ["", f'**{SETUP[t["strategy"]]} · {"做多" if t["side"] == "long" else "做空"} {t["oz"]:.2f} · 净盈亏 ${t["pnl"]:+.2f}**',
                      "", f'{china(t, "entry_utc")} 以 {t["entry"]:.3f} 入场，{china(t, "exit_utc")} 以 {t["exit"]:.3f} 离场（{EXIT[t["reason"]]}）。']
    if r["status"] == "checked":
        rows = r["check_only"]
        lines += ["", "## 启动前验证", "", "以下历史回放仅用于验证程序，未计入上方账户。样本很短，亦未使用事后取得的宏观数据。",
                  "", "|交易日（UTC）|交易|模拟净盈亏|", "|---|---:|---:|"]
        for x in rows:
            lines.append(f'|{x["session"]}|{x["trades"]}|{x["pnl"]:+,.2f}|')
        lines.append(f'|合计|{sum(x["trades"] for x in rows)}|{sum(x["pnl"] for x in rows):+,.2f}|')
    lines += ["", "[策略与风控](README.md) · [独立账本](../paper_gold_xauusd.json) · [本次运行回执](receipt.json)", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    Path("gold/status.md").write_text(page(read(ACCOUNT), read(RECEIPT)), encoding="utf-8")
