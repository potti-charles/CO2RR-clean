/* CO2RR 文献问答 · 本地版前端：零依赖，仅调用同源 /api/*。 */
(function () {
  "use strict";

  const $ = (sel, root) => (root || document).querySelector(sel);
  const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
  const ESC_MAP = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const esc = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, (c) => ESC_MAP[c]);

  const state = { payload: null, doc: null, busy: false, followBusy: false, pageSize: 10, mode: "deepseek", lastTurn: null, activeContext: [] };

  const HISTORY_STORAGE_KEY = "co2rr.lastTurn.v1";
  const HISTORY_ANSWER_MAX_CHARS = 12000;

  function loadSavedTurn() {
    try {
      const raw = window.sessionStorage.getItem(HISTORY_STORAGE_KEY);
      if (!raw) return null;
      const turn = JSON.parse(raw);
      if (turn && typeof turn.query === "string" && typeof turn.answer === "string"
          && turn.query.trim() && turn.answer.trim()) {
        return { query: turn.query, answer: turn.answer.slice(0, HISTORY_ANSWER_MAX_CHARS) };
      }
    } catch (e) { /* sessionStorage unavailable/corrupt: stay stateless */ }
    return null;
  }

  function updateContextNote() {
    const note = $("#context-note");
    if (!note) return;
    note.hidden = !state.lastTurn;
    if (state.lastTurn) {
      const text = $("#context-note-text");
      if (text) {
        text.textContent = "上下文：下一问会带入上一轮回答（约 " + state.lastTurn.answer.length +
          " 字）帮助理解指代，再重新检索；不需要时点右侧清除。";
      }
    }
  }

  function rememberTurn(query, answer) {
    const text = String(answer || "").trim();
    if (!text) return;
    state.lastTurn = { query: String(query || ""), answer: text.slice(0, HISTORY_ANSWER_MAX_CHARS) };
    try { window.sessionStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.lastTurn)); } catch (e) { /* ignore */ }
    updateContextNote();
  }

  function clearSavedTurn() {
    state.lastTurn = null;
    try { window.sessionStorage.removeItem(HISTORY_STORAGE_KEY); } catch (e) { /* ignore */ }
    updateContextNote();
  }

  const REASON_TEXT = {
    tag_maybe: "AI 标为可能命中（maybe）",
    stale_label_record: "label 记录已过期",
    not_in_requirement: "未按本次需求口径标注",
    criterion_mismatch: "标注口径与本次需求不一致",
    confidence_not_high: "label 置信度不够高",
    not_hard_filter_allowed_or_human_rejected: "不允许硬筛或被人审拒绝",
    document_unavailable: "文档不可用",
    verified_high_confidence: "已核实高置信",
  };
  const STOP_TEXT = {
    answered: "已回答",
    node_budget_exhausted: "内容节点证据预算耗尽",
    evidence_insufficient: "原文证据不足",
    stack_exhausted: "候选章节已遍历完",
    root_not_accepted: "顶层分支选择失败",
    root_empty: "文档没有可检索的章节",
  };
  const GUIDANCE_FIELDS = [
    ["problem", "研究对象与问题"],
    ["approach", "思路与方法"],
    ["key_results", "关键结果"],
    ["discussion", "讨论"],
    ["outlook", "展望与未解决问题（仅作者明确表述）"],
    ["boundary", "边界与局限"],
  ];

  function clipText(value, limit) {
    const text = String(value == null ? "" : value).replace(/\s+/g, " ").trim();
    return text.length > limit ? text.slice(0, limit) + "…" : text;
  }

  function guidanceFieldsHtml(g) {
    return GUIDANCE_FIELDS.filter(([key]) => g && g[key])
      .map(([key, label]) => '<div class="field"><h4>' + label + "</h4><p>" + esc(g[key]) + "</p></div>")
      .join("");
  }

  function guidanceKeywordsHtml(g) {
    const kws = g && Array.isArray(g.keywords) ? g.keywords : [];
    if (!kws.length) return "";
    return '<div class="kw-row"><b>关键词</b> ' + kws.map((k) => '<span class="chip keyword">' + esc(k) + "</span>").join("") + "</div>";
  }

  function renderAnswerMarkers(text) {
    return esc(text).replace(
      /\[(\d+)\]/g,
      (_match, n) => '<button type="button" class="cite-marker" data-ref="' + n + '" title="查看引用 [' + n + ']">[' + n + "]</button>"
    );
  }

  function mainAnswerHtml(ans) {
    if (!ans) return "";
    const ver = ans.verification || {};
    let html =
      '<div class="panel-head"><span class="step-num">ANSWER</span><div>' +
      '<div class="eyebrow">SYNTHESIS</div>' +
      '<h2>综合推理回答</h2>' +
      '<p class="panel-sub">基于语义筛选出的全部相关论文的 guidance 精简信息综合推理；关键或不确定之处由总结 AI 按需回溯——先查 guidance，仍不够再查章节树原文。不调用独立复核。</p>' +
      '</div></div>';
    if (ans.answer_accepted && !ans.missing) {
      const sources = ans.sources || [];
      const cits = ans.citations || [];
      html +=
        '<div class="answer-hero">' +
        '<div class="answer-label"><span class="badge ok">综合推理</span>' +
        '<span class="muted small">正文的 [n] 对应论文；点 [n] 可跳到来源清单</span></div>' +
        '<p class="main-answer-text">' + renderAnswerMarkers(ans.answer || "") + "</p></div>";
      if (sources.length) {
        html += '<div class="answer-source-list"><span class="source-list-label">来源</span>';
        for (const s of sources) {
          html +=
            '<span class="source-pill' + (s.used ? "" : " unused") + '" id="source-ref-' + esc(s.ref) + '">' +
            '<span class="source-num">[' + esc(s.ref) + "]</span> " +
            '<span class="source-title" title="' + esc(s.title) + '">' + esc(s.title) + "</span> " +
            '<span class="doc-id">' + esc(s.doc_id) + "</span></span>";
        }
        html += "</div>";
      }
      if (cits.length) {
        const byRef = {};
        cits.forEach((c) => { (byRef[c.ref] = byRef[c.ref] || []).push(c); });
        html +=
          '<details class="audit-details cite-details"><summary>查看按需回溯核实的论断（' + cits.length + " 条）</summary>";
        Object.keys(byRef).map(Number).sort((a, b) => a - b).forEach((ref) => {
          const group = byRef[ref];
          html +=
            '<div class="citation-group" id="cite-group-' + ref + '">' +
            '<div class="cite-group-title">[' + ref + "] " + esc((group[0] || {}).title || "") + "</div>";
          for (const c of group) {
            const isTree = c.basis === "tree";
            const where = isTree
              ? esc(c.block_id || "") + (c.section_path && c.section_path.length ? " · " + esc(c.section_path.join(" › ")) : "")
              : "指导性摘要 guidance";
            html +=
              '<div class="citation"><div class="cite-head"><span>' + where + "</span><span>" +
              (isTree ? '<span class="badge ok">原文 block 已核对</span>' : '<span class="badge muted">guidance 已核对</span>') +
              "</span></div>" +
              (c.claim ? '<p class="small muted">待核实：' + esc(c.claim) + "</p>" : "") +
              '<p class="cite-quote">“' + esc(c.quote || "") + "”</p></div>";
          }
          html += "</div>";
        });
        html += "</details>";
      }
      html +=
        '<p class="review-line">相关论文 ' + esc(ans.candidate_count == null ? sources.length : ans.candidate_count) +
        " 篇 · 总结引用 " + sources.length + " 篇 · 回溯请求 " + esc(ver.requests || 0) +
        " 条（guidance 支持 " + esc(ver.guidance_supported || 0) +
        " · 原文支持 " + esc(ver.tree_supported || 0) +
        " · 矛盾 " + esc(ver.contradicted || 0) +
        " · 未确认 " + esc(ver.unclear || 0) + "）</p>";
      if (ans.warnings && ans.warnings.length) {
        html += '<p class="review-line">warnings: ' + esc(ans.warnings.join("、")) + "</p>";
      }
      if (ans.model) html += '<p class="review-line">模型：' + esc(ans.model) + "</p>";
    } else {
      html +=
        '<div class="answer-refused"><p><strong>' +
        esc(ans.answer || "现有信息不足以给出综合回答。") + "</strong></p></div>";
      if (ans.warnings && ans.warnings.length) {
        html += '<p class="review-line">warnings: ' + esc(ans.warnings.join("、")) + "</p>";
      }
    }
    return html;
  }

  function renderOverview(payload) {
    const panel = $("#main-answer-panel");
    if (!payload || payload.blocked) {
      panel.hidden = true;
      panel.innerHTML = "";
      return;
    }
    const ss = payload.semantic_screen || {};
    const counts = ss.counts || {};
    let html = mainAnswerHtml(payload.answer_result);
    if ((ss.unprocessed || []).length) {
      html += '<div class="notice warn">语义筛选仍有 ' + ss.unprocessed.length +
        ' 篇未处理，已在候选列表中保留并标注；它们没有进入综合推理。</div>';
    }
    html += '<p class="review-line">本次语义筛选：候选 ' + esc(ss.candidate_count == null ? 0 : ss.candidate_count) +
      ' 篇 · relevant ' + esc(counts.relevant || 0) + ' · uncertain ' + esc(counts.uncertain || 0) +
      ' · irrelevant ' + esc(counts.irrelevant || 0) + ' · unprocessed ' + esc(counts.unprocessed || 0) +
      '（综合只使用 relevant 的 guidance；uncertain 不进入综合，没有 8 篇代表上限）</p>';
    panel.innerHTML = html;
    panel.hidden = false;
  }

  function detailOf(data, status) {
    if (!data) return "HTTP " + status;
    if (typeof data.detail === "string") return data.detail;
    if (Array.isArray(data.detail)) {
      return data.detail.map((d) => d.msg || JSON.stringify(d)).join("；");
    }
    return data.message || JSON.stringify(data);
  }

  function showError(message) {
    const el = $("#error");
    el.innerHTML = "<strong>请求失败</strong><div>" + esc(message) + "</div>";
    el.hidden = false;
  }

  function startTimer(el) {
    const t0 = performance.now();
    el.textContent = "0.0";
    const timer = setInterval(() => {
      el.textContent = ((performance.now() - t0) / 1000).toFixed(1);
    }, 100);
    return () => clearInterval(timer);
  }

  async function loadHealth() {
    const el = $("#health");
    try {
      const res = await fetch("/api/health");
      if (!res.ok) throw new Error("HTTP " + res.status);
      const d = await res.json();
      el.classList.remove("bad");
      el.textContent = "已索引 " + d.docs + " 篇论文" + (d.model ? " · " + d.model : "");
      if (d.claude_model) el.title = "Claude: " + d.claude_model;
      if (!d.has_index || d.docs === 0) {
        el.classList.add("bad");
        el.textContent += " · 尚未构建导航索引";
      }
    } catch (err) {
      el.classList.add("bad");
      el.textContent = "本地服务未连接";
    }
  }

  async function loadLabelOptions() {
    const box = $("#label-options");
    if (!box) return;
    try {
      const res = await fetch("/api/label_options");
      if (!res.ok) throw new Error("HTTP " + res.status);
      const d = await res.json();
      const groups = d.groups || [];
      if (!groups.length) {
        box.innerHTML = '<span class="muted">没有可选的 label。</span>';
        return;
      }
      let html = "";
      for (const g of groups) {
        html += '<div class="label-group"><div class="label-group-title"><b>' + esc(g.title) +
          '</b> <span class="muted">' + esc(g.axis) + '</span></div><div class="label-option-list">';
        for (const o of g.options || []) {
          html += '<label class="label-option" title="' + esc(o.definition || "") +
            '"><input type="checkbox" name="userLabel" value="' + esc(o.id) + '"> ' +
            esc(o.label) + ' <span class="muted">' + esc(o.value) + "</span></label>";
        }
        html += "</div></div>";
      }
      html += '<p class="hint">' + esc(d.note || "") + "</p>";
      box.innerHTML = html;
    } catch (err) {
      box.innerHTML = '<span class="muted">label 选项加载失败：' + esc(err && err.message ? err.message : String(err)) + "</span>";
    }
  }

  function selectedLabels() {
    return $$('input[name="userLabel"]:checked').map((x) => x.value);
  }

  function renderNeed(payload) {
    const gate = payload.query_gate || {};
    if (payload.blocked || (gate.scope && gate.scope !== "in_scope")) {
      const labels = gate.suggested_labels || [];
      let gateHtml =
        '<div class="panel-head"><span class="step-num">!</span><div>' +
        "<h2>查询分诊 → 未进入文献检索</h2>" +
        '<p class="panel-sub">先判断问题是否属于 CO2RR 文献问答；乱码、无关闲聊、过于宽泛或越权请求不会进入全库 guidance 筛选。</p></div></div>' +
        '<div class="notice warn"><b>' + esc(gate.scope || "blocked") + "</b> " + esc(gate.reason || "") + "</div>";
      if (gate.clarification) gateHtml += '<p class="definition">' + esc(gate.clarification) + "</p>";
      if (labels.length) {
        gateHtml += '<p class="summary-note">建议 label：' +
          labels.map((x) => '<span class="chip accent">' + esc(x) + "</span>").join(" ") + "</p>";
      }
      gateHtml += '<p class="muted">请换一种更具体的问法，或勾选上面的 label 选项后重试。</p>';
      const gatePanel = $("#need-panel");
      gatePanel.innerHTML = gateHtml;
      gatePanel.hidden = false;
      return;
    }
    const a = payload.need_parse || {};
    const details = a.accepted_details || [];
    const notUsed = a.not_used || [];
    const chips = details.length
      ? details.map((it) => '<span class="chip accent">' + esc(it.axis) + "=" + esc(it.value) + "</span>").join("")
      : '<span class="muted">没有可硬筛的明确条件</span>';
    let html =
      '<div class="panel-head"><span class="step-num">01</span><div>' +
      '<h2>需求解析 → label 条件</h2>' +
      '<p class="panel-sub">单轮解析，只采用 confidence=high 的候选；不调用复核模型。' +
      (a.model ? " 模型：" + esc(a.model) + " ·" : "") +
      " 共 " + Number(a.rounds || 0) + " 轮</p></div></div>" +
      '<div class="summary-line">' + chips +
      '<span class="summary-note">' +
      (details.length ? "进入 label 粗筛" : "不猜 label，直接进入全量 guidance 语义筛选") +
      (notUsed.length ? " · 未采用 " + notUsed.length + " 个候选" : "") +
      "</span></div>";

    let body = "";
    if (details.length) {
      body += '<p class="muted">本次从你的问题里解析出的 label 硬筛条件：</p>';
      for (const it of details) {
        const def = it.definition
          ? it.definition
          : (it.resolved_definition || "") + "（词表默认口径）";
        body +=
          '<div class="need-item">' +
          '<span class="chip accent">' + esc(it.axis) + "=" + esc(it.value) + "</span> " +
          '<span class="badge ok">high</span>' +
          '<p class="definition"><b>判定口径：</b>' + esc(def) + "</p>" +
          (it.quote ? '<blockquote>用户原话：“' + esc(it.quote) + "”</blockquote>" : "") +
          (it.reason ? '<p class="reason">' + esc(it.reason) + "</p>" : "") +
          "</div>";
      }
    } else {
      body +=
        '<div class="empty-note"><b>本轮没有可硬筛的明确条件。</b>' +
        "不猜 label，全部已验证论文直接进入 guidance 语义筛选。</div>";
    }

    if (notUsed.length) {
      body += '<div class="not-used"><b>有候选，但没有进入硬筛（只采用 high 置信候选）：</b><br>';
      for (const it of notUsed) {
        body +=
          '<span class="chip">' + esc(it.axis) + "=" + esc(it.value) + "</span>" +
          "置信=" + esc(it.confidence) +
          (it.feedback ? " · " + esc(it.feedback) : "") + "<br>";
      }
      body += "</div>";
    }
    if (a.proposal && Array.isArray(a.proposal.unsupported) && a.proposal.unsupported.length) {
      body +=
        '<div class="unsupported"><b>词表表达不了的限制（不作硬筛）：</b>' +
        a.proposal.unsupported.map(esc).join("；") + "</div>";
    }
    if (a.proposal && a.proposal.notes) {
      body += '<p class="muted small">' + esc(a.proposal.notes) + "</p>";
    }
    html += '<details class="audit-details"><summary>查看提议、用户原话依据与判定口径（审核用）</summary>' + body + "</details>";
    const panel = $("#need-panel");
    panel.innerHTML = html;
    panel.hidden = false;
  }

  function renderSearch(payload) {
    const report = payload.label_report || {};
    const filters = payload.label_filters || [];
    const counts = report.counts || {};
    const paging = payload.paging || {};
    const kws = payload.search_keywords || [];
    const total = paging.total != null ? paging.total : (counts.returned != null ? counts.returned : "—");
    let html =
      '<div class="panel-head"><span class="step-num">02</span><div>' +
      "<h2>label 命中粗筛 → AI 逐篇阅读 guidance 语义筛选</h2>" +
      '<p class="panel-sub">AI 只读标题、原文摘要和指导性摘要，给每篇标出 hit / maybe 标签。选中的标签全部命中（hit 或 maybe）的论文进入候选；没有返回的标签就是没命中，不再有 absent 状态。每篇候选再由语义筛选 worker 给相关/不相关/不确定回执。</p>' +
      "</div></div>";
    const screeningScope = payload.screening_scope || {};
    if (screeningScope.message) {
      html += '<div class="notice info"><b>筛选范围：</b>' + esc(screeningScope.message) + "</div>";
    }

    const lb = payload.label_build;
    if (lb) {
      const built = lb.built || [];
      const skipped = lb.skipped || [];
      const failed = lb.failed || [];
      html +=
        '<p class="meta-inline">按本次需求生成 / 复用 label：新标注 ' + built.length +
        " 篇 · 复用 " + skipped.length + " 篇" +
        (failed.length ? " · 失败 " + failed.length + " 篇（保留候选，不硬筛）" : "") + "</p>";
    }

    let detailBody = "";
    if (filters.length) {
      html +=
        '<div class="stat-line">' +
        '<span class="ok"><b>' + (counts.hit || 0) + "</b> hit 命中</span>" +
        '<span class="warn"><b>' + (counts.maybe || 0) + "</b> maybe 候选</span>" +
        '<span class="muted"><b>' + (counts.not_matched || 0) + "</b> 未命中</span>" +
        "<span><b>" + total + "</b> 候选</span></div>";
      if (counts.ranked_total != null) {
        detailBody += '<p class="per-filter">全部已验证论文 ' + counts.ranked_total + " 篇；选中的 " + filters.length + " 个标签都要命中（hit 或 maybe 都算命中）。</p>";
      }
      const per = counts.per_filter || [];
      if (per.length) {
        detailBody +=
          '<div class="per-filter">' +
          per
            .map(
              (p) =>
                '<span class="chip">' + esc(p.axis) + "=" + esc(p.value) + "</span>" +
                "hit " + (p.hit || 0) + " · maybe " + (p.maybe || 0) + " · 未命中 " + (p.missing || 0)
            )
            .join("<br>") +
          "</div>";
      }
      if (report.fallback) {
        let msg =
          report.fallback_reason === "no_tag_matches"
            ? "选中的标签没有命中任何论文：已回退到全库未过滤候选，继续做语义筛选。"
            : "已回退：" + (report.fallback_reason || "");
        html +=
          '<div class="notice warn">' + esc(msg) +
          " 这表示标签可能没标到，不代表没有相关论文。</div>";
      } else if ((counts.matched || 0) === 0) {
        html += '<div class="notice info">没有命中任何标签；可以换一个标签或清空筛选项。</div>';
      }
    } else {
      html +=
        '<div class="stat-line"><span><b>' + total + "</b> 篇候选</span>" +
        '<span class="summary-note">本轮没有 label 硬筛，全部已验证论文直接进入 guidance 语义筛选</span></div>';
    }
    if (kws.length) {
      detailBody +=
        '<p class="panel-sub" style="margin-top:10px"><b>检索词</b></p>' +
        '<div class="chips">' + kws.map((k) => '<span class="chip keyword">' + esc(k) + "</span>").join("") + "</div>";
    }
    html +=
      '<details class="audit-details"><summary>' +
      (filters.length ? "查看 label 命中细项与检索词" : "查看检索词") +
      "（" + kws.length + " 个）</summary>" + detailBody + "</details>";
    const panel = $("#search-panel");
    panel.innerHTML = html;
    panel.hidden = false;
  }

  function renderResults(payload) {
    const results = payload.results || [];
    const filters = payload.label_filters || [];
    const paging = payload.paging || {};
    const total = Number(paging.total != null ? paging.total : results.length);
    const page = Number(paging.page || 1);
    const pageSize = Number(paging.page_size || state.pageSize);
    const pages = Number(paging.pages != null ? paging.pages : (total ? Math.ceil(total / pageSize) : 0));
    let html =
      '<div class="panel-head"><span class="step-num">03</span><div>' +
      "<h2>候选论文 · 共 " + total + " 篇</h2>" +
      '<p class="panel-sub">上方综合推理回答只使用其中 relevant 论文的 guidance；uncertain / unprocessed 只列在下方，不进入综合。点“查看详情”可读该篇的完整指导性摘要并继续追问。</p>' +
      "</div></div>";

    if (!results.length) {
      html +=
        '<div class="empty-note">' +
        (total ? "这一页没有结果，请回到上一页。" : "没有候选。可以去掉一个条件、换一种说法，或先检查导航索引与 label 记录是否已建好。") +
        "</div>";
    } else {
      html += '<div class="result-list">';
      results.forEach((it, idx) => {
        const g = it.guidance || {};
        const number = (page - 1) * pageSize + idx + 1;
        let screenBadge = "";
        if (it.screen_decision === "relevant") screenBadge = '<span class="badge ok">AI 语义筛选 · relevant</span>';
        else if (it.screen_decision === "uncertain") screenBadge = '<span class="badge warn">AI 语义筛选 · uncertain</span>';
        else if (it.screen_decision === "unprocessed") screenBadge = '<span class="badge warn">语义筛选未处理</span>';
        let labelBadge = "";
        if (filters.length) {
          if (it.label_state === "hit") labelBadge = '<span class="badge ok">label 命中</span>';
          else if (it.label_state === "maybe") labelBadge = '<span class="badge warn">label maybe · 候选</span>';
          else if (it.label_state === "fallback") labelBadge = '<span class="badge warn">标签未命中 · 全库回退</span>';
          else labelBadge = '<span class="badge muted">label 未命中</span>';
        }
        const flags = (it.label_flags || [])
          .map(
            (f) =>
              '<span class="flag">' + esc(REASON_TEXT[f.reason] || f.reason) +
              (f.axis ? " · " + esc(f.axis) + "=" + esc(f.value) : "") + "</span>"
          )
          .join("");
        const snippet = clipText(g.problem || g.key_results || g.approach || "", 150);
        html +=
          '<article class="result-row" data-doc-id="' + esc(it.doc_id) + '">' +
          '<div class="row-num">' + String(number).padStart(2, "0") + "</div>" +
          '<div class="row-main">' +
          '<button type="button" class="row-title">' + esc(it.title || it.doc_id) + "</button>" +
          '<div class="row-meta"><span class="doc-id">' + esc(it.doc_id) + "</span>" +
          (it.doi ? '<span class="doc-id" title="DOI">' + esc(it.doi) + "</span>" : "") + screenBadge + labelBadge + "</div>" +
          (it.screen_reason ? '<p class="row-snippet">筛选回执：' + esc(clipText(it.screen_reason, 300)) + "</p>" : "") +
          (snippet ? '<p class="row-snippet">' + esc(snippet) + "</p>" : "") +
          (flags ? '<div class="flags">' + flags + "</div>" : "") +
          "</div>" +
          '<div class="row-action"><button type="button" class="choose">查看详情 →</button></div>' +
          "</article>";
      });
      html += "</div>";
      html +=
        '<div class="pager">' +
        '<button type="button" class="ghost" data-page="' + (page - 1) + '"' + (page <= 1 ? " disabled" : "") + ">← 上一页</button>" +
        "<span>第 " + page + " / " + Math.max(pages, 1) + ' 页 <span class="sep">·</span> 第 ' +
        ((page - 1) * pageSize + 1) + "–" + ((page - 1) * pageSize + results.length) +
        " 条，共 " + total + " 条</span>" +
        '<button type="button" class="ghost" data-page="' + (page + 1) + '"' + (page >= pages ? " disabled" : "") + ">下一页 →</button>" +
        "</div>";
    }

    const panel = $("#results-panel");
    panel.innerHTML = html;
    panel.hidden = false;
  }

  function choosePaper(docId) {
    const hit = (state.payload && state.payload.results || []).find((r) => r.doc_id === docId);
    state.doc = { docId: docId, title: (hit && hit.title) || docId };
    $("#follow-title").textContent = state.doc.title;
    $("#follow-doc").textContent = docId;
    const g = (hit && hit.guidance) || {};
    const selectedGuidance = $("#selected-guidance");
    selectedGuidance.innerHTML =
      '<div class="selected-guidance-label">完整指导性摘要 · 审核用</div>' +
      '<div class="guidance-grid">' + guidanceFieldsHtml(g) + "</div>" +
      guidanceKeywordsHtml(g);
    selectedGuidance.hidden = false;
    const traceRefs = $("#trace-refs");
    traceRefs.hidden = false;
    traceRefs.open = false;
    $("#trace-refs-content").innerHTML = "";
    $("#follow-panel").hidden = false;
    $("#answer-panel").hidden = true;
    $("#answer-panel").innerHTML = "";
    $("#follow-query").value = "";
    $$(".result-row").forEach((row) => row.classList.toggle("selected", row.dataset.docId === docId));
    $("#follow-panel").scrollIntoView({ behavior: "smooth", block: "center" });
    setTimeout(() => $("#follow-query").focus(), 200);
  }

  async function loadReferences(docId) {
    const box = $("#trace-refs-content");
    if (!box || !docId) return;
    box.innerHTML = '<p class="muted">正在读取仅用于溯源的参考文献…</p>';
    try {
      const res = await fetch("/api/references?doc_id=" + encodeURIComponent(docId));
      let data = null;
      try { data = await res.json(); } catch (e) { /* ignore */ }
      if (!res.ok) throw new Error(detailOf(data, res.status));
      if (!state.doc || state.doc.docId !== docId) return;
      if (!data.available) {
        box.innerHTML = '<p class="muted">' + esc(data.note || "该文档没有保存参考文献溯源信息。") + "</p>";
        return;
      }
      const entries = data.entries || [];
      let html =
        '<p class="muted">以下只用于核对出处：' +
        "共 " + esc(data.entry_count || entries.length) + " 条，状态 “" + esc(data.status || "") +
        "”。不进入摘要、检索或回答提示词。</p>";
      if (entries.length) {
        html += '<ol class="trace-ref-list">' + entries.map(function (item) {
          return '<li value="' + esc(item.number) + '"><span class="trace-ref-num">[' + esc(item.number) + "]</span> " +
            esc(item.text || "") + "</li>";
        }).join("") + "</ol>";
      } else if (data.raw_text) {
        html += '<pre class="trace-ref-raw">' + esc(data.raw_text) + "</pre>";
      } else {
        html += '<p class="muted">未在 PDF 文本层中找到可解析的参考文献列表。</p>';
      }
      if (data.source_pdf) {
        html += '<p class="muted trace-ref-source">来源 PDF：' + esc(data.source_pdf) + "</p>";
      }
      box.innerHTML = html;
    } catch (err) {
      box.innerHTML = '<p class="muted">参考文献读取失败：' + esc(err && err.message ? err.message : String(err)) + "</p>";
    }
  }

  function clearDoc() {
    state.doc = null;
    $("#follow-panel").hidden = true;
    $("#answer-panel").hidden = true;
    $("#answer-panel").innerHTML = "";
    $("#selected-guidance").innerHTML = "";
    const traceRefs = $("#trace-refs");
    traceRefs.hidden = true;
    traceRefs.open = false;
    $("#trace-refs-content").innerHTML = "";
    $$(".result-row").forEach((row) => row.classList.remove("selected"));
  }

  function renderAnswer(r) {
    const accepted = !!r.answer_accepted && !r.missing;
    let html = '<div class="answer-box">';
    if (accepted) {
      html +=
        '<div class="answer-label"><span class="badge ok">单篇追问回答</span><span>由已读原文块直接生成</span></div>' +
        '<p class="answer-text">' + esc(r.answer || "") + "</p>";
    } else {
      const stop = (r.tree_search || {}).stop_reason || "";
      html +=
        '<div class="answer-label"><span class="badge warn">没有给出正式答案</span></div>' +
        '<div class="answer-refused"><p><strong>' +
        esc(r.answer || "按章节树逐层检索后，证据不足。") +
        "</strong></p><p class=\"small\">停止原因：" + esc(STOP_TEXT[stop] || stop || "未知") +
        (stop ? "（" + esc(stop) + "）" : "") + "</p></div>";
      if (r.rejected_answer) {
        html +=
          '<details><summary>查看未采用的候选回答（不是正式答案）</summary>' +
          '<p class="small">' + esc(r.rejected_answer) + "</p></details>";
      }
    }

    const citations = r.citations || [];
    if (accepted && citations.length) {
      html += '<div class="citations"><h3>引用原文 · ' + citations.length + " 条</h3>";
      for (const c of citations) {
        const path = Array.isArray(c.section_path) ? c.section_path.join(" › ") : (c.section_path || "");
        const bad = c.quote_ok === false;
        html +=
          '<div class="citation"><div class="cite-head"><span>' + esc(c.block_id) + "</span><span>" + esc(path) + "</span>" +
          (bad ? '<span class="cite-bad">引文未逐字匹配原文，请谨慎</span>' : '<span class="badge ok">逐字核对通过</span>') +
          '</div><p class="cite-quote">“' + esc(c.quote || "") + "”</p></div>";
      }
      html += "</div>";
    }

    if (accepted && (r.selected_nodes || []).length) {
      html += '<details><summary>查看本次读到的章节（' + r.selected_nodes.length + "）</summary><div class=\"evidence-list\">";
      for (const n of r.selected_nodes) {
        html +=
          '<div class="evidence"><div class="cite-head"><span>' + esc(n.node_id) + "</span><span>" +
          esc((n.path || []).join(" › ")) + "</span></div>" +
          (n.gist ? "<p>" + esc(n.gist) + "</p>" : "") + "</div>";
      }
      html += "</div></details>";
    }

    if (accepted && (r.evidence_blocks || []).length) {
      html +=
        '<details><summary>查看本次用到的原文块（' + r.evidence_blocks.length + "）</summary><div class=\"evidence-list\">";
      for (const b of r.evidence_blocks) {
        html +=
          '<div class="evidence"><div class="cite-head"><span>' + esc(b.block_id) + "</span><span>" +
          esc(b.kind || "") + "</span><span>" + esc((b.section_path || []).join(" › ")) + "</span></div>" +
          "<p>" + esc(b.text || "") + "</p></div>";
      }
      html += "</div></details>";
    }

    const ts = r.tree_search || {};
    const warnings = r.warnings || [];
    html +=
      '<p class="review-line">逐层树搜索：分支选择 ' + (ts.branch_selections || 0) + " 次 · 证据检查 " +
      (ts.evidence_checks || 0) + " 次 · 停止原因 <b>" + esc(ts.stop_reason || "—") + "</b>" +
      (warnings.length ? " · warnings: " + esc(warnings.join("、")) : "") + "</p>";
    html += "</div>";

    const panel = $("#answer-panel");
    panel.innerHTML = html;
    panel.hidden = false;
    panel.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function onAsk(page = 1) {
    if (state.busy) return;
    const query = $("#query").value.trim();
    if (!query) {
      $("#query").focus();
      return;
    }
    const isNewQuestion = page === 1;
    // Re-asking the same query (e.g. after switching mode) is not a follow-up;
    // don't feed the previous answer back into that identically worded question.
    const isRepeatedQuery = !!(state.lastTurn && state.lastTurn.query.trim() === query);
    const history = isNewQuestion
      ? (state.lastTurn && !isRepeatedQuery ? [state.lastTurn] : [])
      : (state.activeContext || []);
    if (isNewQuestion) state.activeContext = history;
    state.busy = true;
    $("#ask-btn").disabled = true;
    const hideIds = ["error", "need-panel", "search-panel", "results-panel"];
    if (isNewQuestion) hideIds.push("main-answer-panel");
    for (const id of hideIds) $("#" + id).hidden = true;
    clearDoc();
    if (isNewQuestion) {
      state.payload = null;
    }
    $("#loading").hidden = false;
    const stopTimer = startTimer($("#elapsed"));
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: query,
          page: page,
          page_size: state.pageSize,
          mode: state.mode,
          hint: ($("#hint") && $("#hint").value.trim()) || "",
          labels: selectedLabels(),
          workers: Number(($("#workers") && $("#workers").value) || 10),
          history: history,
        }),
      });
      let data = null;
      try { data = await res.json(); } catch (e) { /* ignore */ }
      if (!res.ok) throw new Error(detailOf(data, res.status));
      state.payload = data;
      if (isNewQuestion) {
        const ans = data.answer_result || {};
        if (!data.blocked && ans.answer_accepted && !ans.missing && ans.answer) {
          rememberTurn(query, ans.answer);
        }
        renderOverview(data);
      }
      renderNeed(data);
      if (data.blocked) {
        const sp = $("#search-panel");
        const rp = $("#results-panel");
        sp.hidden = true; sp.innerHTML = "";
        rp.hidden = true; rp.innerHTML = "";
      } else {
        renderSearch(data);
        renderResults(data);
      }
      loadHealth();
      (isNewQuestion ? $("#main-answer-panel") : $("#results-panel")).scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (err) {
      showError(err && err.message ? err.message : String(err));
    } finally {
      stopTimer();
      $("#loading").hidden = true;
      $("#ask-btn").disabled = false;
      state.busy = false;
    }
  }

  async function onFollow() {
    if (state.followBusy) return;
    const query = $("#follow-query").value.trim();
    if (!query) { $("#follow-query").focus(); return; }
    if (!state.doc) return;
    state.followBusy = true;
    $("#follow-btn").disabled = true;
    $("#answer-panel").hidden = true;
    $("#answer-panel").innerHTML = "";
    $("#follow-loading").hidden = false;
    const stopTimer = startTimer($("#follow-elapsed"));
    try {
      const res = await fetch("/api/follow", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ doc_id: state.doc.docId, query: query, mode: state.mode }),
      });
      let data = null;
      try { data = await res.json(); } catch (e) { /* ignore */ }
      if (!res.ok) throw new Error(detailOf(data, res.status));
      renderAnswer(data);
    } catch (err) {
      const p = $("#answer-panel");
      p.innerHTML = '<div class="notice warn"><b>追问没有完成：</b>' + esc(err && err.message ? err.message : String(err)) + "</div>";
      p.hidden = false;
    } finally {
      stopTimer();
      $("#follow-loading").hidden = true;
      $("#follow-btn").disabled = false;
      state.followBusy = false;
    }
  }

  function updateModeUI() {
    $$(".mode-btn").forEach((btn) => btn.classList.toggle("active", btn.dataset.mode === state.mode));
    const url = new URL(window.location.href);
    if (state.mode === "hybrid") url.searchParams.set("mode", "hybrid");
    else url.searchParams.delete("mode");
    window.history.replaceState(null, "", url.toString());
  }

  function setMode(mode) {
    if (mode !== "deepseek" && mode !== "hybrid") return;
    if (state.mode === mode) return;
    if (state.busy) return;
    state.mode = mode;
    updateModeUI();
    if ($("#query").value.trim()) onAsk(1);
  }

  function init() {
    loadHealth();
    loadLabelOptions();
    state.lastTurn = loadSavedTurn();
    updateContextNote();
    const contextClear = $("#context-clear");
    if (contextClear) contextClear.addEventListener("click", clearSavedTurn);
    $$(".mode-btn").forEach((btn) => btn.addEventListener("click", () => setMode(btn.dataset.mode)));
    $("#ask-btn").addEventListener("click", () => onAsk(1));
    $("#follow-btn").addEventListener("click", onFollow);
    $("#clear-doc").addEventListener("click", clearDoc);
    $("#trace-refs").addEventListener("toggle", function () {
      if (this.open && state.doc) loadReferences(state.doc.docId);
    });
    $$(".example").forEach((btn) => {
      btn.addEventListener("click", () => {
        $("#query").value = btn.dataset.q || btn.textContent.trim();
        $("#query").focus();
      });
    });
    $("#results-panel").addEventListener("click", (e) => {
      const pageBtn = e.target.closest("[data-page]");
      if (pageBtn) {
        if (!pageBtn.disabled) onAsk(Number(pageBtn.dataset.page));
        return;
      }
      const btn = e.target.closest(".choose, .row-title");
      if (!btn) return;
      const row = btn.closest(".result-row");
      if (row) choosePaper(row.dataset.docId);
    });
    $("#query").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") onAsk(1);
    });
    $("#main-answer-panel").addEventListener("click", (e) => {
      const marker = e.target.closest(".cite-marker");
      if (!marker) return;
      const ref = marker.dataset.ref;
      const details = $("#main-answer-panel .cite-details");
      if (details) details.open = true;
      const group = document.getElementById("cite-group-" + ref) || document.getElementById("source-ref-" + ref);
      if (group) {
        group.scrollIntoView({ behavior: "smooth", block: "center" });
        group.classList.add("flash");
        setTimeout(() => group.classList.remove("flash"), 1600);
      }
    });
    $("#follow-query").addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") onFollow();
    });
    // Optional deep link: /?q=<url-encoded question> fills the box and asks.
    const params = new URLSearchParams(window.location.search);
    state.mode = params.get("mode") === "hybrid" ? "hybrid" : "deepseek";
    updateModeUI();
    const preset = params.get("q");
    if (preset) {
      $("#query").value = preset;
      onAsk(1).then(() => {
        // Optional: &follow=<question> continues on the first candidate (shareable demo link).
        const followQuestion = params.get("follow");
        if (followQuestion && state.payload && (state.payload.results || []).length) {
          choosePaper(state.payload.results[0].doc_id);
          $("#follow-query").value = followQuestion;
          onFollow();
        }
      });
    }
  }

  init();
})();
