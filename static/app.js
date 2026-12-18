const $ = (selector, root = document) => root.querySelector(selector);
const state = { conversationId: null, busy: false, controller: null, requestId: null, messages: [] };
const chatScroll = $('#chatScroll');
const messageList = $('#messageList');
const welcome = $('#welcome');
const input = $('#messageInput');

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `Request failed (${response.status})`);
  return data;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, char => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[char]));
}

function inlineMarkdown(text) {
  let html = escapeHtml(text);
  html = html.replace(/`([^`]+)`/g, '<code>$1</code>');
  html = html.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
  html = html.replace(/(^|[^*])\*([^*]+)\*/g, '$1<em>$2</em>');
  html = html.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`);
  html = html.replace(/\[(\d+)\]/g, '<a class="citation" href="#source-$1">[$1]</a>');
  return html;
}

function renderMarkdown(markdown) {
  const codeBlocks = [];
  let text = String(markdown || '').replace(/```([\w+-]*)\n?([\s\S]*?)```/g, (_, language, code) => {
    const token = `CODEBLOCKTOKEN${codeBlocks.length}END`;
    codeBlocks.push(`<pre><code class="language-${escapeHtml(language || 'text')}">${escapeHtml(code.trimEnd())}</code></pre>`);
    return token;
  });
  const rows = text.split('\n');
  const html = [];
  let paragraph = [];
  let listType = null;
  let tableRows = [];
  const closeList = () => { if (listType) { html.push(`</${listType}>`); listType = null; } };
  const flushParagraph = () => { if (paragraph.length) { html.push(`<p>${inlineMarkdown(paragraph.join('<br>'))}</p>`); paragraph = []; } };
  const flushTable = () => {
    if (!tableRows.length) return;
    const cells = line => line.replace(/^\s*\||\|\s*$/g, '').split('|').map(cell => cell.trim());
    const header = cells(tableRows[0]);
    const body = tableRows.slice(1).filter(line => !/^\s*\|?\s*:?-{3,}/.test(line));
    html.push(`<table><thead><tr>${header.map(cell => `<th>${inlineMarkdown(cell)}</th>`).join('')}</tr></thead><tbody>${body.map(line => `<tr>${cells(line).map(cell => `<td>${inlineMarkdown(cell)}</td>`).join('')}</tr>`).join('')}</tbody></table>`);
    tableRows = [];
  };
  for (const line of rows) {
    const trimmed = line.trim();
    if (trimmed.includes('|') && /^\s*\|/.test(line)) { flushParagraph(); closeList(); tableRows.push(line); continue; }
    flushTable();
    const codeMatch = trimmed.match(/^CODEBLOCKTOKEN(\d+)END$/);
    if (codeMatch) { flushParagraph(); closeList(); html.push(codeBlocks[Number(codeMatch[1])]); continue; }
    if (!trimmed) { flushParagraph(); closeList(); continue; }
    const heading = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (heading) { flushParagraph(); closeList(); const level = heading[1].length + 1; html.push(`<h${level}>${inlineMarkdown(heading[2])}</h${level}>`); continue; }
    const item = trimmed.match(/^([-*]|\d+\.)\s+(.+)$/);
    if (item) {
      flushParagraph();
      const type = /^\d/.test(item[1]) ? 'ol' : 'ul';
      if (listType !== type) { closeList(); html.push(`<${type}>`); listType = type; }
      html.push(`<li>${inlineMarkdown(item[2])}</li>`); continue;
    }
    closeList();
    paragraph.push(trimmed);
  }
  flushParagraph(); closeList(); flushTable();
  return html.join('').replace(/CODEBLOCKTOKEN(\d+)END/g, (_, i) => codeBlocks[Number(i)] || '');
}

function formatDate(value) {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.valueOf()) ? '' : date.toLocaleDateString(undefined, { month: 'short', day: 'numeric' });
}

function renderSources(sources = []) {
  if (!sources.length) return '';
  return `<div class="source-list">${sources.map((source, index) => {
    const host = (() => { try { return new URL(source.url).hostname.replace(/^www\./, ''); } catch { return 'Web source'; } })();
    return `<a class="source-card" id="source-${index + 1}" href="${escapeHtml(source.url)}" target="_blank" rel="noopener noreferrer"><span class="source-title"><span class="source-number">${index + 1}</span>${escapeHtml(source.title || 'Untitled source')}</span><div class="source-domain">${escapeHtml(host)} ↗</div></a>`;
  }).join('')}</div>`;
}

function addMessage(message, { scroll = true } = {}) {
  const row = document.createElement('article');
  row.className = `message-row ${message.role}`;
  const avatar = document.createElement('div');
  avatar.className = 'message-avatar';
  avatar.textContent = message.role === 'assistant' ? 'R' : 'Y';
  const content = document.createElement('div');
  content.className = 'message-content';
  const bubble = document.createElement('div');
  bubble.className = 'message-bubble';
  if (message.role === 'assistant') bubble.innerHTML = renderMarkdown(message.content) + renderSources(message.sources);
  else bubble.textContent = message.content;
  content.appendChild(bubble);
  if (message.role === 'assistant') {
    const tools = document.createElement('div');
    tools.className = 'message-tools';
    const copy = document.createElement('button');
    copy.className = 'tool-button'; copy.type = 'button'; copy.textContent = 'Copy';
    copy.addEventListener('click', async () => { await navigator.clipboard.writeText(message.content); showToast('Answer copied'); });
    tools.appendChild(copy);
    const regenerate = document.createElement('button');
    regenerate.className = 'tool-button'; regenerate.type = 'button'; regenerate.textContent = 'Regenerate';
    regenerate.addEventListener('click', () => sendMessage('', { regenerate: true }));
    tools.appendChild(regenerate);
    content.appendChild(tools);
  }
  if (message.role === 'user') { row.append(content, avatar); } else { row.append(avatar, content); }
  messageList.appendChild(row);
  if (scroll) requestAnimationFrame(() => { chatScroll.scrollTop = chatScroll.scrollHeight; });
}

function renderConversation(messages) {
  state.messages = messages || [];
  messageList.replaceChildren();
  welcome.hidden = state.messages.length > 0;
  state.messages.forEach(message => addMessage(message, { scroll: false }));
  requestAnimationFrame(() => { chatScroll.scrollTop = chatScroll.scrollHeight; });
}

function showToast(message) {
  const toast = $('#toast'); toast.textContent = message; toast.classList.add('visible');
  clearTimeout(showToast.timer); showToast.timer = setTimeout(() => toast.classList.remove('visible'), 2100);
}

async function refreshConversations() {
  try {
    const conversations = await api('/api/conversations');
    const query = $('#conversationSearch').value.trim().toLowerCase();
    const list = $('#conversationList'); list.replaceChildren();
    const filtered = conversations.filter(item => `${item.title} ${item.preview || ''}`.toLowerCase().includes(query));
    if (!filtered.length) { list.innerHTML = `<div class="empty-history">${query ? 'No matching conversations' : 'Your chats will appear here'}</div>`; return; }
    for (const conversation of filtered) {
      const item = document.createElement('div'); item.className = `conversation-item${conversation.id === state.conversationId ? ' active' : ''}`;
      const open = document.createElement('button'); open.className = 'conversation-open'; open.type = 'button';
      open.innerHTML = `<span class="conversation-title">${escapeHtml(conversation.title)}</span><span class="conversation-date">${formatDate(conversation.updated_at)}</span>`;
      open.addEventListener('click', () => openConversation(conversation.id));
      const del = document.createElement('button'); del.className = 'delete-chat'; del.type = 'button'; del.title = 'Delete conversation'; del.setAttribute('aria-label', `Delete ${conversation.title}`); del.textContent = '×';
      del.addEventListener('click', async event => { event.stopPropagation(); if (!confirm('Delete this conversation?')) return; await api(`/api/conversations/${conversation.id}`, { method: 'DELETE' }); if (state.conversationId === conversation.id) startNewChat(); await refreshConversations(); showToast('Conversation deleted'); });
      item.append(open, del); list.appendChild(item);
    }
  } catch (error) { console.error(error); }
}

async function openConversation(id) {
  try {
    const conversation = await api(`/api/conversations/${id}`);
    state.conversationId = id; renderConversation(conversation.messages); refreshConversations(); closeMobileSidebar();
  } catch (error) { showToast(error.message); }
}

function startNewChat() {
  if (state.busy) stopGeneration();
  state.conversationId = null; state.messages = []; renderConversation([]); refreshConversations(); input.focus(); closeMobileSidebar();
}

function setBusy(busy) {
  state.busy = busy;
  const button = $('#sendButton');
  button.innerHTML = busy ? '<span>■</span>' : '<span>↑</span>';
  button.setAttribute('aria-label', busy ? 'Stop response' : 'Send message');
  button.title = busy ? 'Stop response' : 'Send message';
  button.classList.toggle('stop-button', busy);
  input.disabled = busy;
}

function showTyping() {
  removeTyping();
  const row = document.createElement('div'); row.className = 'message-row assistant'; row.id = 'typingRow';
  row.innerHTML = '<div class="message-avatar">R</div><div class="message-content"><div class="typing"><span></span><span></span><span></span><span class="status-text">Searching sources and drafting an answer</span></div></div>';
  messageList.appendChild(row); chatScroll.scrollTop = chatScroll.scrollHeight;
}
function removeTyping() { $('#typingRow')?.remove(); }

async function sendMessage(value, options = {}) {
  if (state.busy) return;
  const message = options.regenerate ? '' : (value ?? input.value).trim();
  if (!options.regenerate && !message) return;
  if (!options.regenerate) {
    welcome.hidden = true;
    const userMessage = { role: 'user', content: message };
    state.messages.push(userMessage); addMessage(userMessage);
    input.value = ''; input.style.height = 'auto';
  }
  state.requestId = crypto.randomUUID();
  state.controller = new AbortController();
  setBusy(true); showTyping();
  try {
    const data = await api('/api/chat', {
      method: 'POST', signal: state.controller.signal,
      body: JSON.stringify({ conversation_id: state.conversationId, request_id: state.requestId, message, regenerate: !!options.regenerate }),
    });
    state.conversationId = data.conversation_id;
    removeTyping(); state.messages.push(data.message); addMessage(data.message);
    await refreshConversations();
  } catch (error) {
    removeTyping();
    if (error.name === 'AbortError') { showToast('Response stopped'); }
    else {
      const banner = document.createElement('div'); banner.className = 'error-banner'; banner.textContent = error.message;
      messageList.appendChild(banner); chatScroll.scrollTop = chatScroll.scrollHeight;
    }
  } finally {
    setBusy(false); state.controller = null; state.requestId = null; input.focus();
  }
}

async function stopGeneration() {
  if (!state.busy) return;
  const requestId = state.requestId;
  if (requestId) api(`/api/chat/${requestId}/cancel`, { method: 'POST' }).catch(() => {});
  state.controller?.abort();
  removeTyping(); setBusy(false); showToast('Stopping response…');
}

function setTheme(theme) {
  document.documentElement.dataset.theme = theme;
  localStorage.setItem('researchai-theme', theme);
  $('#themeIcon').textContent = theme === 'dark' ? '☀' : '☾';
  $('#themeLabel').textContent = theme === 'dark' ? 'Light mode' : 'Dark mode';
  $('#dialogTheme').textContent = theme === 'dark' ? 'Dark' : 'Light';
}
function closeMobileSidebar() { $('#sidebar').classList.remove('open'); $('#mobileScrim').classList.remove('visible'); }
function toggleMobileSidebar(open) { $('#sidebar').classList.toggle('open', open); $('#mobileScrim').classList.toggle('visible', open); }

$('#chatForm').addEventListener('submit', event => { event.preventDefault(); if (state.busy) stopGeneration(); else sendMessage(); });
input.addEventListener('keydown', event => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); sendMessage(); } });
input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = `${Math.min(input.scrollHeight, 180)}px`; });
$('#newChat').addEventListener('click', startNewChat);
$('#clearConversation').addEventListener('click', async () => { if (!state.conversationId) { startNewChat(); return; } if (confirm('Clear this conversation? This will delete it from history.')) { await api(`/api/conversations/${state.conversationId}`, { method: 'DELETE' }); startNewChat(); showToast('Conversation cleared'); } });
$('#conversationSearch').addEventListener('input', refreshConversations);
$('#themeToggle').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
$('#dialogTheme').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
$('#settingsButton').addEventListener('click', () => $('#settingsDialog').showModal());
$('#closeSettings').addEventListener('click', () => $('#settingsDialog').close());
$('#openSidebar').addEventListener('click', () => toggleMobileSidebar(true));
$('#closeSidebar').addEventListener('click', closeMobileSidebar);
$('#mobileScrim').addEventListener('click', closeMobileSidebar);
document.querySelectorAll('.prompt-card').forEach(button => button.addEventListener('click', () => sendMessage(button.dataset.prompt)));

setTheme(localStorage.getItem('researchai-theme') || 'light');
refreshConversations().then(async () => {
  try {
    const rows = await api('/api/conversations');
    if (rows.length) await openConversation(rows[0].id);
  } catch (error) { console.error(error); }
});
