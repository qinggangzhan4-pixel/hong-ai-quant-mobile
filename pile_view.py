"""Streamlit tab for dated 打地桩 observations. No position or order side effects."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

def reports(root):
    root=Path(root)
    def read(name):
        try:
            return json.loads((root/name).read_text(encoding='utf8'))
        except (OSError,ValueError):
            return {}
    archive=read('pile_reviews.json')
    found={r['session']:r for r in archive.get('sessions',[])
           if r.get('cross_checked') and r.get('status')=='verified'}
    scan=read('paper_scan_result.json')
    request=read('paper_scan_request.json')
    report=scan.get('pile_driver') or {}
    if (scan.get('session_verified') and report.get('session') and
        report['session']==scan.get('session')==request.get('session') and
        scan.get('request_id')==request.get('request_id')):
        # A complete, reconciled review is retained if the cloud data source is partial.
        found.setdefault(report['session'],report)
    return found,request.get('session')

def row(it):
    bonus=it['bonuses']
    def mark(key):
        value=bonus[key]
        return '缺数据' if value is None else ('是' if value else '否')
    reasons=list(it['exclusions'])
    if it.get('reason'):reasons.append(it['reason'])
    return {'分组':it['group'],'股票':it['name'],'代码':it['symbol'],'涨幅 %':round(it['pct_change'],2),
            '收盘':it['close'],'昨量倍数':round(it['volume_multiple'],2),'信号低点':it['low'],
            '分时':{'confirmed':'已核实','not_confirmed':'未通过','unverified':'待核实'}[it['intraday']],
            '下破时刻':it.get('sell_at','—'),'突破昨高':it.get('break_high_at','—'),
            '收盘位置 %':round(it['close_position_pct'],2),'30 分钟反弹占比 %':it.get('rally_pct_of_range'),
            '量超前三日各日':mark('volume_beats_each_of_prev3'),'收盘突破昨高':mark('close_above_prev_high'),
            '涨幅超 5%':mark('gain_over_5pct'),'说明':'、'.join(reasons) or '仅观察',
            '分时来源':it.get('source','—')}

def render(st,root):
    found,expected=reports(root)
    st.subheader('打地桩 · 收盘观察')
    st.caption('日线筛选与分时复核独立于原有评分。只做研究记录，不生成交易指令。')
    if not found:
        st.info('尚无可核验的收盘记录。')
        return
    sessions=sorted(found,reverse=True)
    if expected and expected>sessions[0]:
        st.warning(f'{expected} 完整结果尚未发布，下方为历史记录。')
    d=st.selectbox('信号交易日',sessions,key='pile_session')
    r=found[d]
    if r.get('status')=='unavailable':
        st.warning('当日数据源未能完成日线筛选。')
        return
    cols=st.columns(3)
    cols[0].metric('可比较',f"{r['checked']:,}")
    cols[1].metric('日线入围',r['daily_count'])
    cols[2].metric('优选 / 基础',f"{r['counts']['优选']} / {r['counts']['基础']}")
    if 'traded' in r:
        n=len(r.get('no_reference',[]))
        st.caption(f"{d}　{r['market']}　有成交 {r['traded']:,} 只　缺昨日行情 {n} 只　"
                   f"价量初筛 {r['outside_count']} 只")
    else:
        st.warning(f"{d} 仅有{r['market']}初筛，未完成全市场分时核验。")
    if r.get('status') in ('partial','partial_minutes'):
        st.warning('存在未核验的行情。相应股票保留待核验标记，不计入优选或基础组。')
    if r.get('cross_checked'):
        st.caption('已用同花顺 iFinD 和 BaoStock 交叉核对。收盘位置按当日振幅计算。')
    if r.get('quantity_discrepancies'):
        st.caption('部分非候选股票的成交量来源有差异，初选名单已独立比对一致。')
    with st.expander('规则与观察条件'):
        st.write('低开后继续下探并跌破昨低，最高价突破昨高，量大于昨日，收阳且收在全天振幅顶部 20%。')
        st.write('10:00 前或当时下破，全天低点先于首次突破昨高。见低后任一连续 30 分钟内，从分钟低价到后续分钟收盘的最大反弹达到全天振幅的 50%。不跨午休。')
        st.write('优选要求量超前三日各日、收盘突破昨高、较昨收涨幅大于 5%。三项未齐、其余通过的归入基础。')
        st.write('次日只观察回落承接，跌破信号日最低价视为形态失效。弱市防范继续下探，多头行情观察强势延续。')
        st.caption('20%、10:00、30 分钟和 50% 是本次为图示设定的量化口径。财务、风险公告和可成交性需另行核实。')
    if not r['candidates']:
        st.info('该范围内没有符合日线条件的股票。')
        return
    table=pd.DataFrame([row(it) for it in r['candidates']])
    selected=st.radio('查看范围',['优选和基础','全部日线入围','未通过或排除','待核验'],horizontal=True,key='pile_filter')
    groups={'优选和基础':['优选','基础'],'未通过或排除':['未通过','原仓排除'],'待核验':['待核验']}
    visible=table if selected not in groups else table[table['分组'].isin(groups[selected])]
    if visible.empty:
        st.info('当前分组没有股票。')
    else:
        st.dataframe(visible,hide_index=True,use_container_width=True)
    st.caption('信号低点是形态失效的参考边界。成交量以昨日为基准。横向滑动可查看分时、优选条件和排除原因。')
    st.download_button('下载全部日线入围明细',table.to_csv(index=False).encode('utf-8-sig'),
                       f'pile_{d}.csv','text/csv',key='pile_export')
