#pragma once
#ifdef _WIN32
namespace illama::net {
inline bool iocp_enabled() {
    static const bool enabled=[] {const char * v=std::getenv("ILLAMA_CLUSTER_IOCP");return v&&std::strcmp(v,"1")==0;}();
    return enabled;
}
class CompletionPort {
    struct Operation : OVERLAPPED {
        std::mutex mutex;
        std::condition_variable cv;
        bool done=false;
        DWORD bytes=0,error=0;
        Operation() {std::memset(static_cast<OVERLAPPED*>(this),0,sizeof(OVERLAPPED));}
    };
    HANDLE port_;
public:
    CompletionPort() {
        port_=CreateIoCompletionPort(INVALID_HANDLE_VALUE,nullptr,0,1);
        if (!port_) throw NetworkError("IOCP creation failed");
        std::thread([this] {
            for (;;) {
                DWORD bytes=0;ULONG_PTR key=0;OVERLAPPED * overlapped=nullptr;
                const bool ok=GetQueuedCompletionStatus(port_,&bytes,&key,&overlapped,INFINITE)!=FALSE;
                const DWORD error=ok?0:GetLastError();
                if (!overlapped) continue;
                auto * op=static_cast<Operation*>(overlapped);
                std::lock_guard<std::mutex> lock(op->mutex);
                op->bytes=bytes;op->error=error;op->done=true;op->cv.notify_one();
            }
        }).detach();
    }
    void associate(SOCKET socket) {
        if (!CreateIoCompletionPort(reinterpret_cast<HANDLE>(socket),port_,0,0)) throw NetworkError("socket IOCP association failed: "+std::to_string(GetLastError()));
    }
    DWORD perform(SOCKET socket,WSABUF * buffers,DWORD count,bool writing,int timeout) {
        Operation op;DWORD flags=0,bytes=0;
        const int rc=writing?WSASend(socket,buffers,count,&bytes,0,&op,nullptr):WSARecv(socket,buffers,count,&bytes,&flags,&op,nullptr);
        if (rc==SOCKET_ERROR && WSAGetLastError()!=WSA_IO_PENDING) throw NetworkError("overlapped socket submission failed: "+std::to_string(WSAGetLastError()));
        std::unique_lock<std::mutex> lock(op.mutex);
        const bool completed=op.cv.wait_for(lock,std::chrono::seconds(timeout),[&] {return op.done;});
        if (!completed) {
            lock.unlock();CancelIoEx(reinterpret_cast<HANDLE>(socket),&op);lock.lock();
            // Cancellation also completes through the port. Keep the buffers and
            // OVERLAPPED alive until that completion has been consumed.
            op.cv.wait(lock,[&] {return op.done;});
            throw NetworkError("overlapped socket operation timed out");
        }
        if (op.error) throw NetworkError("overlapped socket operation failed: "+std::to_string(op.error));
        return op.bytes;
    }
};
inline CompletionPort & completion_port() {static auto * port=new CompletionPort;return *port;}
}
#endif
