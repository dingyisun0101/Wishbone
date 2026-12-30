//! Count outstanding calls from admission through the final transfer.
//! No device lock is held while a caller acquires host workspace.
use super::*;

#[derive(Debug)]
struct Slot {
    info: Device,
    capacity: usize,
    pending: usize,
}

#[derive(Debug)]
pub(super) struct Queue(Mutex<Vec<Slot>>);

pub(crate) struct Lease<'a> {
    owner: &'a Queue,
    slot: usize,
}
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.owner.0.lock().unwrap()[self.slot].pending -= 1;
    }
}

impl Queue {
    pub(super) fn new(devices: impl Iterator<Item = (Device, usize)>) -> Self {
        Self(Mutex::new(
            devices
                .map(|(info, capacity)| Slot {
                    info,
                    capacity,
                    pending: 0,
                })
                .collect(),
        ))
    }
    pub(super) fn admit(&self, target: Execution, ordered: bool) -> Result<(Device, Lease<'_>)> {
        let mut slots = self.0.lock().unwrap();
        let preferred = slots
            .first()
            .ok_or_else(|| unsupported("no admitted GPU"))?;
        // Never trade away the preferred device's memory ceiling to avoid
        // queuing. Keep ties in device order to favor input reuse.
        let slot = match target {
            Execution::Gpu if ordered => Some(0),
            Execution::Gpu => slots
                .iter()
                .enumerate()
                .filter(|(_, c)| c.capacity >= preferred.capacity)
                .min_by_key(|(_, c)| c.pending)
                .map(|(i, _)| i),
            Execution::Device(d) => slots.iter().position(|s| s.info == d),
            _ => None,
        }
        .ok_or_else(|| unsupported("requested device is outside runtime allocation"))?;
        slots[slot].pending += 1;
        Ok((slots[slot].info, Lease { owner: self, slot }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn device(ordinal: usize) -> Device {
        Device {
            ordinal,
            memory: 8192,
            units: 8,
            fp32_to_fp64: 64,
        }
    }

    #[test]
    fn required_routes_balance_without_reducing_capacity_or_changing_pins() -> Result<()> {
        let queue =
            Queue::new([(device(1), 4096), (device(0), 1024), (device(2), 4096)].into_iter());
        let (first, a) = queue.admit(Execution::Gpu, false)?;
        let (second, b) = queue.admit(Execution::Gpu, false)?;
        assert_eq!((first, second), (device(1), device(2)));
        assert_eq!(queue.admit(Execution::Gpu, false)?.0, first);
        drop(b);
        assert_eq!(queue.admit(Execution::Gpu, true)?.0, first);
        assert_eq!(
            queue.admit(Execution::device(device(0)), false)?.0,
            device(0)
        );
        assert!(queue.admit(Execution::device(device(3)), false).is_err());
        drop(a);
        assert_eq!(queue.admit(Execution::Gpu, false)?.0, first);
        Ok(())
    }

    #[test]
    fn simultaneous_requests_share_distinct_queues_and_release_leases() {
        let queue = Queue::new((0..3).map(|id| (device(id), 4096)));
        let barrier = std::sync::Barrier::new(6);
        std::thread::scope(|scope| {
            let calls: Vec<_> = (0..6)
                .map(|_| {
                    scope.spawn(|| {
                        let (device, _lease) = queue.admit(Execution::Gpu, false).unwrap();
                        barrier.wait();
                        device.ordinal()
                    })
                })
                .collect();
            let mut assigned = calls
                .into_iter()
                .map(|call| call.join().unwrap())
                .collect::<Vec<_>>();
            assigned.sort_unstable();
            assert_eq!(assigned, [0, 0, 1, 1, 2, 2]);
        });
        assert!(queue.0.lock().unwrap().iter().all(|s| s.pending == 0));
    }
}
