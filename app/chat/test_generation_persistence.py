"""Deterministic generation persistence races against the real memory-backed save function."""
import ast,copy,sys,threading,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chat_generation as cg


class Persistence(unittest.TestCase):
    def setUp(self):
        self.state={'id':'chat','messages':[{'role':'user','content':'first'}],'model':'test'}
        source=ast.parse(Path(__file__).with_name('illama_chat.py').read_text(encoding='utf-8'))
        function=next(node for node in source.body if isinstance(node,ast.FunctionDef) and node.name=='persist_chat_generation')
        def save_chat(value):self.state.clear();self.state.update(copy.deepcopy(value))
        namespace={'STORE_LOCK':threading.RLock(),'get_chat':lambda _:copy.deepcopy(self.state),
            'save_chat':save_chat,'now_iso':lambda:'test','make_title':lambda _:'test'}
        exec(compile(ast.Module(body=[function],type_ignores=[]),'<actual persist_chat_generation>','exec'),namespace)
        self.save=namespace['persist_chat_generation']

    def store_with_old(self,save):
        store=cg.GenerationStore(lambda _:copy.deepcopy(self.state),save,lambda *args:None)
        old=cg.Generation(store,{'messages':self.state['messages']},self.state);old.state='running'
        store.by_id[old.id]=old;store.by_chat[old.chat_id]=old
        return store,old

    def test_terminal_save_orders_next_request_and_hides_premature_event(self):
        for action in ('finish','fail','cancel'):
            with self.subTest(action=action):
                waiting=threading.Event();release=threading.Event();attempted=threading.Event();errors=[];new_jobs=[]
                def save(snapshot,request):
                    if snapshot['id']==old.id and snapshot['state'] in ('completed','failed','cancelled'):
                        waiting.set()
                        if not release.wait(5):raise RuntimeError('test save release timed out')
                    self.save(snapshot,request)
                store,old=self.store_with_old(save)
                answer={'id':'chat','model':'test','messages':old.messages+[{'role':'assistant','content':'answer'}]}
                def terminal():
                    try:
                        if action=='finish':old.finish({'chat':answer})
                        else:old.fail('test',cancelled=action=='cancel')
                    except Exception as error:errors.append(error)
                def start_next():
                    attempted.set()
                    try:new_jobs.append(store.start({'chat_id':'chat','messages':answer['messages']+[{'role':'user','content':'second'}]}))
                    except Exception as error:errors.append(error)
                old_thread=threading.Thread(target=terminal);new_thread=threading.Thread(target=start_next)
                # Do not start actual inference producers when start() admits the new job.
                with patch.object(cg.threading,'Thread',return_value=NS(start=lambda:None)):
                    old_thread.start()
                    try:
                        self.assertTrue(waiting.wait(5));new_thread.start();self.assertTrue(attempted.wait(5))
                        lock_acquired=store.lock.acquire(blocking=False)
                        if lock_acquired:store.lock.release()
                        self.assertFalse(lock_acquired,'new requests must wait for the terminal write')
                        view_acquired=old.condition.acquire(blocking=False)
                        if view_acquired:old.condition.release()
                        self.assertFalse(view_acquired,'done/error must not be visible before saving')
                    finally:
                        release.set();old_thread.join(5)
                        if new_thread.ident is not None:new_thread.join(5)
                self.assertFalse(old_thread.is_alive());self.assertFalse(new_thread.is_alive());self.assertEqual(errors,[])
                self.assertEqual(len(new_jobs),1);new=new_jobs[0]
                self.assertEqual(self.state['generation']['id'],new.id)
                self.assertIs(store.current('chat'),new)
                self.assertTrue(any(message.get('content')=='second' for message in self.state['messages']))

    def test_late_old_snapshot_cannot_overwrite_new_generation(self):
        store,old=self.store_with_old(self.save)
        old.finish({'chat':copy.deepcopy(self.state)})
        with patch.object(cg.threading,'Thread',return_value=NS(start=lambda:None)):
            new=store.start({'chat_id':'chat','messages':[{'role':'user','content':'new'}]})
        expected=copy.deepcopy(self.state)
        store.persist(old)
        self.assertEqual(self.state,expected)
        self.assertEqual(self.state['generation']['id'],new.id)

    def test_active_request_still_rejects_duplicate_and_terminal_is_saved(self):
        store,old=self.store_with_old(self.save)
        with self.assertRaises(cg.GenerationConflict):store.start({'chat_id':'chat'})
        old.finish({'chat':copy.deepcopy(self.state)})
        self.assertEqual(self.state['generation']['state'],'completed')
        self.assertFalse(self.state['generation']['active'])
        self.assertEqual(list(old.stream())[-1]['type'],'done')
        self.assertEqual(self.state['generation']['sequence'],old.sequence)

    def test_failed_completion_write_never_emits_done(self):
        def save(snapshot,request):
            if snapshot['state']=='completed':raise OSError('disk full')
            self.save(snapshot,request)
        store,job=self.store_with_old(save)
        store.producer=lambda *args:{'chat':copy.deepcopy(self.state)}
        store._run(job)
        self.assertEqual(job.state,'failed');self.assertFalse(job.active)
        self.assertIsNone(job.response)
        self.assertNotIn('done',[event['type'] for _,event in job.events])
        self.assertEqual(job.events[-1][1]['type'],'error')
        self.assertEqual(self.state['generation']['state'],'failed')
        self.assertEqual(self.state['generation']['sequence'],job.sequence)

    def test_failed_error_write_still_releases_memory_state(self):
        def save(snapshot,request):raise OSError('disk unavailable')
        store,job=self.store_with_old(save)
        store._run(job)
        self.assertEqual(job.state,'failed');self.assertFalse(job.active)
        self.assertFalse(store.serial.locked())
        self.assertNotIn('done',[event['type'] for _,event in job.events])
        self.assertEqual(job.events[-1][1]['type'],'error')
        self.assertIn('disk unavailable',job.error)

    def test_initial_write_failure_rolls_back_registration(self):
        def save(snapshot,request):raise OSError('initial save failed')
        store=cg.GenerationStore(lambda _:copy.deepcopy(self.state),save,lambda *args:None)
        with patch.object(cg.threading,'Thread') as worker:
            with self.assertRaises(OSError):store.start({'chat_id':'chat'})
        worker.assert_not_called()
        self.assertEqual(store.by_id,{})
        self.assertIsNone(store.current('chat'))

    def test_initial_write_failure_restores_previous_finished_job(self):
        store,old=self.store_with_old(self.save)
        old.finish({'chat':copy.deepcopy(self.state)})
        before=copy.deepcopy(self.state)
        def save(snapshot,request):raise OSError('initial save failed')
        store.save=save
        with self.assertRaises(OSError):store.start({'chat_id':'chat','messages':[{'role':'user','content':'new'}]})
        self.assertIs(store.current('chat'),old)
        self.assertEqual(list(store.by_id),[old.id])
        self.assertEqual(self.state,before)


class BrowserPersistence(unittest.TestCase):
    def setUp(self):
        self.state={'id':'chat','messages':[{'role':'user','content':'first'}],'model':'test'}
        self.disk_lock=threading.RLock()
        self.pause_read=None
        self.responses=[]
        def get_chat(chat_id):
            with self.disk_lock:
                chat=copy.deepcopy(self.state) if chat_id=='chat' else None
            if self.pause_read:self.pause_read()
            return chat
        def save_chat(chat):
            with self.disk_lock:
                self.state.clear();self.state.update(copy.deepcopy(chat))
        def json_response(handler,payload,status=200):
            # The actual HTTP path must release both locks before socket I/O.
            self.assertFalse(self.store.lock._is_owned())
            self.assertFalse(self.disk_lock._is_owned())
            self.responses.append((status,copy.deepcopy(payload)))
        self.namespace={'STORE_LOCK':self.disk_lock,'get_chat':get_chat,'save_chat':save_chat,
            'now_iso':lambda:'test','make_title':lambda _:'test','sanitize_messages':copy.deepcopy,
            'get_request_json':lambda handler:handler.data,'json_response':json_response}
        source=ast.parse(Path(__file__).with_name('illama_chat.py').read_text(encoding='utf-8'))
        functions=[node for node in source.body if isinstance(node,ast.FunctionDef) and
                   node.name in ('persist_chat_generation','chat_generation_snapshot')]
        handler=next(node for node in source.body if isinstance(node,ast.ClassDef) and node.name=='Handler')
        functions.append(next(node for node in handler.body if isinstance(node,ast.FunctionDef) and node.name=='do_POST'))
        exec(compile(ast.Module(body=functions,type_ignores=[]),'<actual browser persistence>','exec'),self.namespace)
        self.store=cg.GenerationStore(get_chat,self.namespace['persist_chat_generation'],lambda *args:None)
        self.namespace['CHAT_GENERATIONS']=self.store

    def save_request(self,**data):
        handler=NS(path='/save_chat',data={'id':'chat',**data},local_runtime_request=lambda:False,
                   api_settings_request=lambda:False)
        self.namespace['do_POST'](handler)

    def race_read_against_new_completion(self,browser_action):
        read=threading.Event();release=threading.Event();finished=threading.Event();errors=[];jobs=[]
        def pause():
            if threading.current_thread() is browser and not read.is_set():
                read.set()
                if not release.wait(5):raise RuntimeError('browser read release timed out')
        self.pause_read=pause
        def browse():
            try:browser_action()
            except Exception as exc:errors.append(exc)
        def complete_new():
            try:
                job=self.store.start({'chat_id':'chat','messages':[{'role':'user','content':'new request'}]})
                jobs.append(job)
                job.finish({'chat':{'id':'chat','model':'test','messages':[
                    {'role':'user','content':'new request'},{'role':'assistant','content':'new answer'}]}})
            except Exception as exc:errors.append(exc)
            finally:finished.set()
        browser=threading.Thread(target=browse);producer=threading.Thread(target=complete_new)
        with patch.object(cg.threading,'Thread',return_value=NS(start=lambda:None)):
            browser.start()
            try:
                self.assertTrue(read.wait(5))
                # If the read is unprotected, force completion before its stale
                # write. Otherwise completion correctly waits for the save.
                unprotected=self.store.lock.acquire(blocking=False)
                if unprotected:self.store.lock.release()
                producer.start()
                if unprotected:self.assertTrue(finished.wait(5))
            finally:
                release.set();browser.join(5)
                if producer.ident is not None:producer.join(5)
        self.assertFalse(browser.is_alive());self.assertFalse(producer.is_alive());self.assertEqual(errors,[])
        self.assertEqual(len(jobs),1)
        self.assertEqual(self.state['generation']['id'],jobs[0].id)
        self.assertEqual(self.state['generation']['state'],'completed')
        self.assertEqual(self.state['messages'][-1]['content'],'new answer')

    def test_browser_save_cannot_overwrite_a_new_completed_generation(self):
        self.race_read_against_new_completion(lambda:self.save_request(messages=[{'role':'user','content':'old browser'}]))
        self.assertEqual(self.responses[0][0],200)

    def test_restart_snapshot_cannot_overwrite_a_new_completed_generation(self):
        self.state['generation']={'id':'before restart','state':'running','active':True}
        self.race_read_against_new_completion(lambda:self.namespace['chat_generation_snapshot']('chat'))

    def test_active_and_settings_only_saves_preserve_history(self):
        with patch.object(cg.threading,'Thread',return_value=NS(start=lambda:None)):
            job=self.store.start({'chat_id':'chat','messages':self.state['messages']})
        job.publish({'type':'delta','content':'partial answer'})
        self.store.persist(job)
        before=copy.deepcopy(self.state['messages'])
        self.save_request(messages=[],settings={'temperature':0.7})
        self.assertEqual(self.state['messages'],before)
        self.assertEqual(self.state['settings'],{'temperature':0.7})
        job.finish({'chat':copy.deepcopy(self.state)})
        before=copy.deepcopy(self.state['messages'])
        self.save_request(messages=[],settings={'temperature':0.9},settings_only=True)
        self.assertEqual(self.state['messages'],before)
        self.assertEqual(self.state['settings'],{'temperature':0.9})
        self.assertTrue(all(status==200 for status,_ in self.responses))

    def test_inactive_rewind_and_continue_still_save_selected_history(self):
        messages=[{'role':'user','content':'first'},{'role':'assistant','content':'answer'},
                  {'role':'user','content':'later'},{'role':'assistant','content':'later answer'}]
        self.state['messages']=copy.deepcopy(messages)
        with patch.object(cg.threading,'Thread',return_value=NS(start=lambda:None)):
            old=self.store.start({'chat_id':'chat','messages':messages})
            old.finish({'chat':{'id':'chat','model':'test','messages':messages}})
            self.save_request(messages=messages[:2])
            self.assertEqual(self.state['messages'],messages[:2])
            new=self.store.start({'chat_id':'chat','messages':messages[:2],'append_to_index':1})
        new.publish({'type':'delta','content':'continued'})
        self.store.persist(new)
        self.assertEqual(self.state['messages'][-1]['content'],'answer\n\ncontinued')
        new.finish({'chat':copy.deepcopy(self.state)})
        self.save_request(messages=messages[:1])
        self.assertEqual(self.state['messages'],messages[:1])

    def test_missing_chat_returns_404_without_holding_locks(self):
        self.save_request(id='missing',messages=[])
        self.assertEqual(self.responses,[(404,{'error':'chat not found'})])


if __name__=='__main__':unittest.main()
