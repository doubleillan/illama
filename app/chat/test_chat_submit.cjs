const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const script = fs.readFileSync(path.join(__dirname, 'web', 'inference-network.js'), 'utf8');

function chatPage(messages, draft = '') {
  const calls = [];
  const page = {
    document: {getElementById: id => id === 'sendStopBtn'},
    currentChatId: 'chat', chatOpenRevision: 1, isSending: false, messages,
    inputEl: {value: draft, focus() {}}, pendingAttachments: [],
    validateThinkingInput: () => true, renderPendingAttachments() {}, autoGrowTextarea() {}, render() {},
    setStatus(text) { page.status = text; },
    addError: assert.fail,
    async saveCurrentChat() {},
    async generateAssistantFromCurrentHistory() {
      calls.push({chat: page.currentChatId, messages: structuredClone(page.messages)});
    }
  };
  page.window = page;
  vm.runInNewContext(script, page);
  return {page, calls};
}

test('an empty draft resubmits the unanswered message with its attachments exactly once', async () => {
  const message = {role: 'user', content: 'Question', attachments: [{name: 'sample.txt'}]};
  const {page, calls} = chatPage([message]);
  await page.sendMessage();
  assert.deepEqual(calls, [{chat: 'chat', messages: [message]}]);
  assert.deepEqual(page.messages, [message]);
});

test('an empty draft in a new or answered chat gives feedback without submitting', async () => {
  for (const history of [[], [{role: 'user', content: 'Earlier'}, {role: 'assistant', content: 'Answer'}]]) {
    const {page, calls} = chatPage(history);
    await page.sendMessage();
    assert.deepEqual(calls, []);
    assert.ok(page.status);
  }
});

test('a second send during the draft save cannot enqueue the same message again', async () => {
  const {page, calls} = chatPage([], 'New question');
  let finishSave;
  page.saveCurrentChat = () => new Promise(resolve => { finishSave = resolve; });
  const first = page.sendMessage();
  await page.sendMessage();
  assert.equal(calls.length, 0);
  finishSave();
  await first;
  assert.deepEqual(calls.map(call => call.messages.map(m => m.content)), [['New question']]);
});

test('navigating while saving does not send the message into the newly opened chat', async () => {
  const {page, calls} = chatPage([], 'First chat only');
  let finishSave;
  page.saveCurrentChat = () => new Promise(resolve => { finishSave = resolve; });
  const pending = page.sendMessage();
  page.chatOpenRevision++;
  page.currentChatId = 'another-chat';
  finishSave();
  await pending;
  assert.deepEqual(calls, []);
});

test('Continue sends the selected thought and reads the output control again at each click', async () => {
  const source = fs.readFileSync(path.join(__dirname, 'illama_chat.py'), 'utf8');
  const history = [{role:'user', content:'Q'}, {role:'assistant', content:'', thinking:'미완성'}];
  const requests = [];
  const page = {
    window:{savedDecodeLimit:()=>7}, AbortController, crypto:{randomUUID:() => String(requests.length)}, MAX_CONTEXT:1048576,
    numPredictInput:{value:'512'}, currentChatId:'test', chatOpenRevision:2, currentController:null,
    modelSelect:{value:'illama/test'}, isSending:false, messages:history, validateThinkingInput:() => true,
    render() {}, async saveCurrentChat() {}, setStatus() {}, setSending(v) {page.isSending = v;},
    thinkingReady:Promise.resolve(), thinkingSelection:() => true, getInputCtx:() => 16000,
    getNumCtx:() => 32000, getSamplingSettings:() => ({}), currentSettings:() => ({}),
    systemPromptInput:{value:''}, mathToolsToggle:{checked:false}, webSearchToggle:{checked:false},
    watchChatGeneration:async () => {}, fetch:async (_, req) => {
      requests.push(JSON.parse(req.body));
      return {ok:true, status:202, json:async () => ({generation:{}})};
    }
  };
  for (const name of ['getOutputCtx', 'compactMessagesForOllama', 'generateAssistantFromCurrentHistory', 'continueFromAssistant']) {
    const match = source.match(new RegExp('^(?:async )?function ' + name + '\\([^]*?^}', 'm'));
    assert.ok(match, name);
    vm.runInNewContext(match[0], page);
  }
  for (const limit of [512, 1792]) {
    page.numPredictInput.value = String(limit);
    await page.continueFromAssistant(1);
    const req = requests.at(-1);
    assert.equal(req.tps_limit, 7);
    assert.equal(req.output_ctx, limit);
    assert.equal(req.num_predict, limit);
    assert.equal(req.messages.at(-1).thinking, '미완성');
    assert.equal(req.hidden_continue, true);
    assert.equal(req.append_to_index, 1);
  }
});

test('live input reuses send, keeps its draft through acknowledgement, and cannot cancel the run', async () => {
  const source = fs.readFileSync(path.join(__dirname, 'illama_chat.py'), 'utf8');
  const controls = source.slice(source.indexOf('const liveDrafts ='), source.indexOf('let currentGenerationId'));
  const calls = [];
  const page = {currentGenerationId:'run', currentChatId:'chat', isSending:true, inputEl:{value:''},
    sendStopBtn:{classList:{toggle(){}}, setAttribute(){}}, crypto:require('node:crypto').webcrypto,
    autoGrowTextarea(){}, setStatus(){}, addError:assert.fail, abortRequest:assert.fail, sendMessage:assert.fail,
    fetch:async (route, options) => {
      calls.push([route,JSON.parse(options.body)]);
      return {ok:true,json:async()=>({state:'pending'})};
    }
  };
  vm.runInNewContext(controls,page);
  const generation={id:'run',active:true,live_input_open:true};
  page.observeLiveInput(generation);
  page.refreshComposerButton();
  assert.equal(page.sendStopBtn.textContent,'■');
  page.inputEl.value='서울 시간으로';
  page.refreshComposerButton();
  assert.equal(page.sendStopBtn.textContent,'↑');
  page.handleSendStop();
  await new Promise(resolve=>setImmediate(resolve));
  await page.sendLiveInput();
  assert.equal(calls.length,1);
  const [route, body]=calls[0];
  assert.equal(route,'/chat_input');
  assert.equal(body.generation_id,'run');
  assert.equal(page.inputEl.value,'서울 시간으로');
  page.observeLiveInput({...generation,live_inputs:[{id:body.id,state:'applied'}]});
  page.refreshComposerButton();
  assert.equal(page.inputEl.value,'');
  assert.equal(page.sendStopBtn.textContent,'■');
  page.inputEl.value='새 초안';
  page.observeLiveInput({...generation,active:false,live_input_open:false});
  assert.equal(page.inputEl.value,'새 초안');
  assert.equal(!!page.canSendLive(),false);
});
