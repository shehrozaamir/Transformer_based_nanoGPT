let activeTypingTimer = null;

function updateTempUI(val) {
  const num = parseFloat(val);
  document.getElementById('temp-val').innerText = num.toFixed(2);
  const mode = document.getElementById('temp-mode');
  if (num <= 0.45) {
    mode.innerText = 'Precise';
  } else if (num <= 0.85) {
    mode.innerText = 'Balanced';
  } else {
    mode.innerText = 'Creative';
  }
}

function setQuestion(q) {
  const input = document.getElementById('question-input');
  input.value = q;
  input.focus();
}

function clearQuestion() {
  const input = document.getElementById('question-input');
  input.value = '';
  input.focus();
}

function clearHistory() {
  if (activeTypingTimer) {
    clearInterval(activeTypingTimer);
    activeTypingTimer = null;
  }
  const feed = document.getElementById('chat-feed');
  feed.innerHTML = `
    <div class="empty-state" id="empty-state">
      <div class="empty-orb"><i class="fa-solid fa-brain"></i></div>
      <h3>Ready for Neural Inference</h3>
      <p>Select a dataset question on the left or type your own prompt to watch the Transformer generate an answer token by token.</p>
    </div>
  `;
}

async function checkHealth() {
  const statusText = document.getElementById('api-status-text');
  const dot = document.getElementById('status-dot');
  const banner = document.getElementById('checkpoint-banner');

  try {
    const res = await fetch('/api/health');
    const data = await res.json();

    if (data.model_ready) {
      dot.classList.remove('warn');
      banner.style.display = 'none';
      const paramsM = (data.total_params / 1e6).toFixed(2) + 'M';
      statusText.innerText = `GPT Online · ${data.device.toUpperCase()} · ${paramsM}`;
      document.getElementById('metric-params').innerText = paramsM;
      document.getElementById('arch-meta').innerText =
        `${data.n_layer} Layers · ${data.n_head} Heads · ${data.n_embd} Dim · ${data.dataset_questions} Q&A Pairs`;
      document.getElementById('spec-vocab').innerText = `Vocab ${data.vocab_size} · Block ${data.block_size}`;
      document.getElementById('spec-heads').innerText = `${data.n_head} Heads × ${data.n_embd / data.n_head} Head Dim`;
      document.getElementById('spec-layers').innerText = `${data.n_layer} Transformer Blocks`;
      document.getElementById('spec-device').innerText = `FastAPI (${data.device.toUpperCase()})`;
    } else {
      dot.classList.add('warn');
      banner.style.display = 'flex';
      statusText.innerText = 'Waiting for gpt_qa.pt';
      document.getElementById('arch-meta').innerText = `${data.dataset_questions || 0} Q&A Pairs Ready`;
    }
  } catch (err) {
    dot.classList.add('warn');
    statusText.innerText = 'API Offline';
  }
}

async function loadExamples() {
  const wrap = document.getElementById('examples-container');
  try {
    const res = await fetch('/api/examples?count=5');
    const data = await res.json();
    if (!data.examples || data.examples.length === 0) {
      wrap.innerHTML = '<span class="chip">No sample questions found</span>';
      return;
    }
    wrap.innerHTML = '';
    data.examples.forEach((item) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'chip';
      btn.onclick = () => setQuestion(item.question);

      const topicSpan = document.createElement('span');
      topicSpan.className = 'chip-topic';
      topicSpan.innerText = item.topic ? `[${item.topic}]` : '[QA]';

      btn.appendChild(topicSpan);
      btn.appendChild(document.createTextNode(item.question));
      wrap.appendChild(btn);
    });
  } catch (err) {
    wrap.innerHTML = '<span class="chip">Unable to load dataset examples</span>';
  }
}

async function askTransformer() {
  const input = document.getElementById('question-input');
  const question = input.value.trim();
  if (!question) {
    input.focus();
    return;
  }

  const btn = document.getElementById('btn-ask');
  const temperature = parseFloat(document.getElementById('temp-slider').value);
  const topK = parseInt(document.getElementById('topk-slider').value, 10);
  const maxTokens = parseInt(document.getElementById('tokens-slider').value, 10);

  btn.disabled = true;
  btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> <span>Decoding Tokens...</span>';

  const feed = document.getElementById('chat-feed');
  const empty = document.getElementById('empty-state');
  if (empty) empty.remove();

  const card = document.createElement('div');
  card.className = 'qa-card';

  const qRow = document.createElement('div');
  qRow.className = 'qa-question';
  const qBadge = document.createElement('span');
  qBadge.className = 'qa-badge q';
  qBadge.innerText = 'Q';
  const qText = document.createElement('span');
  qText.innerText = question;
  qRow.append(qBadge, qText);

  const aRow = document.createElement('div');
  aRow.className = 'qa-answer-row';
  const aBadge = document.createElement('span');
  aBadge.className = 'qa-badge a';
  aBadge.innerText = 'GPT';
  const aText = document.createElement('div');
  aText.className = 'qa-answer-text';
  const cursor = document.createElement('span');
  cursor.className = 'typing-cursor';
  aText.appendChild(cursor);
  aRow.append(aBadge, aText);

  const metaBar = document.createElement('div');
  metaBar.className = 'qa-meta-bar';
  metaBar.innerHTML = '<span>Running forward passes...</span>';

  card.append(qRow, aRow, metaBar);
  feed.appendChild(card);
  feed.scrollTop = feed.scrollHeight;

  try {
    const res = await fetch('/api/ask', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        question,
        max_new_tokens: maxTokens,
        temperature,
        top_k: topK,
      }),
    });

    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || `Server error (${res.status})`);
    }

    document.getElementById('metric-latency').innerText = `${data.elapsed_ms} ms`;
    document.getElementById('metric-speed').innerText = `${data.tokens_per_sec} tok/s`;
    document.getElementById('metric-tokens').innerText = `${data.tokens_generated}`;

    const answerStr = data.answer;
    if (activeTypingTimer) clearInterval(activeTypingTimer);

    let idx = 0;
    const textNode = document.createTextNode('');
    aText.insertBefore(textNode, cursor);

    activeTypingTimer = setInterval(() => {
      if (idx < answerStr.length) {
        textNode.nodeValue += answerStr.charAt(idx);
        idx++;
        feed.scrollTop = feed.scrollHeight;
      } else {
        clearInterval(activeTypingTimer);
        activeTypingTimer = null;
        cursor.remove();
        btn.disabled = false;
        btn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> <span>Generate Neural Answer</span>';
      }
    }, 18);

    metaBar.innerHTML = '';
    const statsSpan = document.createElement('span');
    statsSpan.innerText = `${data.tokens_generated} tokens · ${data.elapsed_ms} ms · Temp ${data.temperature} · Top-K ${data.top_k || 'Off'}`;

    const actions = document.createElement('div');
    actions.className = 'qa-actions';

    const copyBtn = document.createElement('button');
    copyBtn.type = 'button';
    copyBtn.className = 'mini-btn';
    copyBtn.innerHTML = '<i class="fa-solid fa-copy"></i> Copy';
    copyBtn.onclick = () => {
      navigator.clipboard.writeText(answerStr);
      copyBtn.innerHTML = '<i class="fa-solid fa-check"></i> Copied';
      setTimeout(() => (copyBtn.innerHTML = '<i class="fa-solid fa-copy"></i> Copy'), 1400);
    };

    const speakBtn = document.createElement('button');
    speakBtn.type = 'button';
    speakBtn.className = 'mini-btn';
    speakBtn.innerHTML = '<i class="fa-solid fa-volume-high"></i> Read';
    speakBtn.onclick = () => {
      if (!window.speechSynthesis) return;
      window.speechSynthesis.cancel();
      window.speechSynthesis.speak(new SpeechSynthesisUtterance(answerStr));
    };

    actions.append(copyBtn, speakBtn);
    metaBar.append(statsSpan, actions);
  } catch (err) {
    cursor.remove();
    aText.style.color = '#fca5a5';
    aText.innerText = err.message;
    metaBar.innerText = 'Inference failed';
    btn.disabled = false;
    btn.innerHTML = '<i class="fa-solid fa-wand-magic-sparkles"></i> <span>Generate Neural Answer</span>';
  }
}

document.getElementById('question-input').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    askTransformer();
  }
});

checkHealth();
loadExamples();
