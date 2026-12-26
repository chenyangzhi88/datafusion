use std::sync::{Arc, mpsc};
use std::time::Duration;
use parking_lot::Mutex;
use tokio::sync::oneshot;

use datafusion_common::Result;
use datafusion_execution::memory_pool::{
    GreedyMemoryPool, MemoryLimit, MemoryPool, MemoryReservation,
};

/// Match the process pool: only fallible admission may grow a reservation.
#[derive(Debug)]
struct Bounded(GreedyMemoryPool, Option<Mutex<Gate>>);

#[derive(Debug)]
struct Gate {
    skip: usize,
    start: Option<oneshot::Sender<std::thread::ThreadId>>,
    release: mpsc::Receiver<()>,
}

pub(crate) struct Pause {
    start: oneshot::Receiver<std::thread::ThreadId>,
    release: mpsc::Sender<()>,
}

pub(crate) const WAIT: Duration = Duration::from_secs(10);

impl Pause {
    pub(crate) async fn blocked(self) -> mpsc::Sender<()> {
        let worker = tokio::time::timeout(WAIT, self.start).await
            .expect("spill never started").expect("spill worker stopped");
        assert_ne!(worker, std::thread::current().id());
        self.release
    }
}

/// Stop at an actual IPC fragment, with the file open and writer lock held.
pub(crate) fn paused(bytes: usize, skip: usize) -> (Arc<dyn MemoryPool>, Pause) {
    let (started, start) = oneshot::channel();
    let (release, released) = mpsc::channel();
    let gate = Gate { skip, start: Some(started), release: released };
    (Arc::new(Bounded(GreedyMemoryPool::new(bytes), Some(Mutex::new(gate)))),
     Pause { start, release })
}

pub(crate) fn sparse_batch() -> Result<arrow::array::RecordBatch> {
    use arrow::array::{ArrayRef, RecordBatch, StringViewBuilder};
    let mut views = StringViewBuilder::new();
    let id = views.append_block(arrow::buffer::Buffer::from_vec(vec![b'x'; 4096]));
    views.try_append_view(id, 0, 128)?;
    Ok(RecordBatch::try_from_iter([("v", Arc::new(views.finish()) as ArrayRef)])?)
}

pub(crate) fn bounded(bytes: usize) -> Arc<dyn MemoryPool> {
    Arc::new(Bounded(GreedyMemoryPool::new(bytes), None))
}

impl MemoryPool for Bounded {
    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        panic!("infallible growth of {reservation:?} by {additional} bytes");
    }

    fn try_grow(&self, reservation: &MemoryReservation, bytes: usize) -> Result<()> {
        if let Some(gate) = &self.1
            && reservation.consumer().name() == "SpillViewCompaction"
        {
            let mut gate = gate.lock();
            if gate.skip > 0 {
                gate.skip -= 1;
            } else if let Some(start) = gate.start.take() {
                start.send(std::thread::current().id()).unwrap();
                gate.release.recv_timeout(WAIT).expect("runtime could not run while spilling");
            }
        }
        self.0.try_grow(reservation, bytes)
    }

    fn shrink(&self, reservation: &MemoryReservation, bytes: usize) {
        self.0.shrink(reservation, bytes);
    }

    fn reserved(&self) -> usize {
        self.0.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.0.memory_limit()
    }
}
