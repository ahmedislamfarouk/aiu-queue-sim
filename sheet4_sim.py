"""Sheet 4: simulating queueing models.

Every simulator follows the event handling of Lecture 5 (slides 4 to 7):
  Tnow = simulation clock, Ta = time of next arrival, Td = time of next departure,
  s = service time sample, tau = inter-arrival time sample.
  If Ta < Td the next event is an arrival, otherwise a departure.
  The server starts idle and the first job arrives at Tnow = 0.
Samples use the inverse transform of Lecture 4 (slide 10): x = -(1/rate) ln U.
Output analysis follows Lecture 5 (slides 18 to 23) for warm-up deletion and
independent replications (R = 30 runs with separate seeds), and Lecture 4 (slide 26)
for 95% confidence intervals using the Student-t multiplier t_{29, 0.975} = 2.0452.
"""
from collections import deque
import math
import random
import statistics

INF = float("inf")


def exp_sample(rate):
    U = 1.0 - random.random()                 # U in (0, 1], so ln U is defined
    return -math.log(U) / rate                # inverse transform (L4 s.10): -(1/rate) ln U


def replicate(run, R=30, seed=42, t_crit=2.0452):
    """Replication method: R independent runs; returns (mean, 95% CI half-width) with t_{29,0.975}."""
    outs = []
    for r in range(R):
        random.seed(seed + r)
        outs.append(run())
    keys = outs[0].keys()
    return {k: (statistics.mean(o[k] for o in outs),
                t_crit * statistics.stdev(o[k] for o in outs) / math.sqrt(R))
            for k in keys}


# ---------------------------------------------------------------------------------------------
# Q1. M/M/1 with FCFS. Output: mean waiting time of the jobs that waited (non-zero wait).
# ---------------------------------------------------------------------------------------------
def mm1_fcfs(lam, mu, N=100_000, warm=5_000):
    Tnow, Ta, Td = 0.0, 0.0, INF
    n = nq = 0                                # jobs in system, jobs in queue
    queue = deque()                           # arrival times of waiting jobs (FCFS)
    waits = []
    while len(waits) < N + warm:
        if Ta < Td:                           # ---- arrival event ----
            Tnow = Ta
            tau = exp_sample(lam)
            Ta = Tnow + tau                   # schedule the next arrival
            n += 1
            if n == 1:                        # server idle -> busy
                waits.append(0.0)
                s = exp_sample(mu)
                Td = Tnow + s                 # schedule its departure
            else:                             # place job in queue and record arrival time
                nq += 1
                queue.append(Tnow)
        else:                                 # ---- departure event ----
            Tnow = Td
            n -= 1
            if nq > 0:                        # job at head of queue starts service
                nq -= 1
                waits.append(Tnow - queue.popleft())
                s = exp_sample(mu)
                Td = Tnow + s
            else:                             # server idle
                Td = INF
    w = waits[warm:]                          # delete the warm-up period
    delayed = [x for x in w if x > 0]
    return {"Tw_delayed": statistics.mean(delayed), "Tw_all": statistics.mean(w),
            "P_wait": len(delayed) / len(w)}


# ---------------------------------------------------------------------------------------------
# Q2. One M/M/1 server with different queueing disciplines. Output: mean response time.
#     A job is [arrival time, service time, remaining time].
# ---------------------------------------------------------------------------------------------
def mm1_rr(lam, mu, q, N=100_000, warm=5_000):
    """Round robin with quantum q: a job runs for min(q, remaining) and re-joins the tail."""
    Tnow, Ta, Td = 0.0, 0.0, INF
    queue, job, done = deque(), None, []      # ready queue, job in service, finished jobs
    while len(done) < N + warm:
        if Ta < Td:                           # ---- arrival event ----
            Tnow = Ta
            Ta = Tnow + exp_sample(lam)
            s = exp_sample(mu)
            new = [Tnow, s, s]
            if job is None:
                job = new
                sl = min(q, job[2])           # length of its time slice
                Td = Tnow + sl
            else:
                queue.append(new)
        else:                                 # ---- end of a time slice ----
            Tnow = Td
            job[2] -= sl
            if job[2] <= 1e-12:               # finished -> departure
                done.append((Tnow - job[0], job[1]))
            else:                             # not finished -> back to tail of queue
                queue.append(job)
            if queue:
                job = queue.popleft()
                sl = min(q, job[2])
                Td = Tnow + sl
            else:
                job, Td = None, INF
    return _response(done[warm:])


def mm1_sptf(lam, mu, N=100_000, warm=5_000):
    """Shortest processing time first (non-preemptive): pick shortest waiting job at departure."""
    Tnow, Ta, Td = 0.0, 0.0, INF
    queue, job, done = [], None, []
    while len(done) < N + warm:
        if Ta < Td:
            Tnow = Ta
            Ta = Tnow + exp_sample(lam)
            s = exp_sample(mu)
            if job is None:
                job = [Tnow, s, s]
                Td = Tnow + s
            else:
                queue.append([Tnow, s, s])
        else:
            Tnow = Td
            done.append((Tnow - job[0], job[1]))
            if queue:
                k = min(range(len(queue)), key=lambda i: queue[i][1])   # shortest service time
                job = queue.pop(k)
                Td = Tnow + job[1]
            else:
                job, Td = None, INF
    return _response(done[warm:])


def mm1_srptf(lam, mu, N=100_000, warm=5_000):
    """Shortest remaining processing time first (preemptive): shorter arrival preempts running job."""
    Tnow, Ta, Td = 0.0, 0.0, INF
    queue, job, done = [], None, []
    while len(done) < N + warm:
        if Ta < Td:
            Tnow = Ta
            Ta = Tnow + exp_sample(lam)
            s = exp_sample(mu)
            new = [Tnow, s, s]
            if job is None:
                job, Td = new, Tnow + s
            else:
                job[2] = Td - Tnow                      # remaining time of running job
                if new[2] < job[2]:                     # preempt: old job returns to queue
                    queue.append(job)
                    job, Td = new, Tnow + s
                else:
                    queue.append(new)
        else:
            Tnow = Td
            done.append((Tnow - job[0], job[1]))
            if queue:
                k = min(range(len(queue)), key=lambda i: queue[i][2])   # shortest remaining time
                job = queue.pop(k)
                Td = Tnow + job[2]
            else:
                job, Td = None, INF
    return _response(done[warm:])


def mm1_fcfs_r(lam, mu, N=100_000, warm=5_000):
    """FCFS reference for Q2 (same output format)."""
    return mm1_rr(lam, mu, INF, N, warm)      # infinite quantum never interrupts -> FCFS


def _response(done):
    r = [x for x, _ in done]
    short = [x for x, s in done if s < 0.05]  # jobs shorter than half the mean (Ts = 0.1)
    long_ = [x for x, s in done if s > 0.3]   # jobs longer than 3 times the mean
    return {"R": statistics.mean(r), "R_short": statistics.mean(short),
            "R_long": statistics.mean(long_)}


# ---------------------------------------------------------------------------------------------
# Q3. M/M/1/K. An arrival that finds K jobs in the system is lost.
# ---------------------------------------------------------------------------------------------
def mm1k(lam, Ts, K, N=500_000, warm=5_000):
    Tnow, Ta, Td = 0.0, 0.0, INF
    Twarm = 0.0                               # clock time at end of warm-up
    n, queue = 0, deque()
    arrivals = lost = 0
    resp = []
    while arrivals < N + warm:
        if Ta < Td:
            Tnow = Ta
            Ta = Tnow + exp_sample(lam)
            arrivals += 1
            if arrivals == warm:              # start empirical observation clock
                Twarm = Tnow
            if n == K:                        # system full -> packet is lost
                if arrivals > warm:
                    lost += 1
                continue
            n += 1
            if n == 1:
                Td = Tnow + exp_sample(1 / Ts)
                head = (Tnow, arrivals > warm)
            else:
                queue.append((Tnow, arrivals > warm))
        else:
            Tnow = Td
            n -= 1
            if head[1]:
                resp.append(Tnow - head[0])
            if queue:
                head = queue.popleft()
                Td = Tnow + exp_sample(1 / Ts)
            else:
                Td = INF
    return {"P_loss": lost / N, "loss_rate": lost / (Tnow - Twarm), "R": statistics.mean(resp)}


def mm1k_theory(lam, Ts, K):
    rh = lam * Ts
    p0 = (1 - rh) / (1 - rh ** (K + 1)) if rh != 1 else 1 / (K + 1)
    pK = rh ** K * p0
    Q = sum(k * rh ** k * p0 for k in range(K + 1))
    lam_eff = (1 - pK) * lam
    return {"P_loss": pK, "loss_rate": pK * lam, "R": Q / lam_eff}


# ---------------------------------------------------------------------------------------------
# Q4. Multi-server. Td becomes a list with one next-departure time per server.
# ---------------------------------------------------------------------------------------------
def mmm(lam, mu, m, N=100_000, warm=5_000):
    """M/M/m: one common queue, m servers."""
    Tnow, Ta = 0.0, 0.0
    Td = [INF] * m                            # next departure of each server
    arr = [None] * m                          # arrival time of job on each server
    queue, resp = deque(), []
    while len(resp) < N + warm:
        j = min(range(m), key=lambda i: Td[i])        # server with earliest departure
        if Ta < Td[j]:                                # ---- arrival event ----
            Tnow = Ta
            Ta = Tnow + exp_sample(lam)
            idle = [i for i in range(m) if Td[i] == INF]
            if idle:                                  # idle server takes the job
                i = idle[0]
                arr[i], Td[i] = Tnow, Tnow + exp_sample(mu)
            else:
                queue.append(Tnow)
        else:                                         # ---- departure from server j ----
            Tnow = Td[j]
            resp.append(Tnow - arr[j])
            if queue:
                arr[j], Td[j] = queue.popleft(), Tnow + exp_sample(mu)
            else:
                Td[j] = INF
    return {"R": statistics.mean(resp[warm:])}


def m_separate(lam, mu, m, N=100_000, warm=5_000):
    """m separate M/M/1 queues: each arrival picks a queue at random (no jockeying)."""
    Tnow, Ta = 0.0, 0.0
    Td = [INF] * m
    queues = [deque() for _ in range(m)]      # arrival times; head of deque = job in service
    resp = []
    while len(resp) < N + warm:
        j = min(range(m), key=lambda i: Td[i])
        if Ta < Td[j]:
            Tnow = Ta
            Ta = Tnow + exp_sample(lam)
            i = int(m * random.random())      # random queue choice: floor(m * U) in 0..m-1
            queues[i].append(Tnow)
            if len(queues[i]) == 1:
                Td[i] = Tnow + exp_sample(mu)
        else:
            Tnow = Td[j]
            resp.append(Tnow - queues[j].popleft())
            Td[j] = Tnow + exp_sample(mu) if queues[j] else INF
    return {"R": statistics.mean(resp[warm:])}


def mmm_theory(lam, mu, m):
    rh, Ts = lam / mu, 1 / mu
    rho = rh / m
    top = rh ** m / math.factorial(m)
    Ec = top / (top + (1 - rho) * sum(rh ** k / math.factorial(k) for k in range(m)))
    return Ts + Ec * Ts / (m * (1 - rho))


def erlang_b(m, rh):
    """E_B(m, rho_hat) = (rho^m / m!) / sum_{k=0}^{m} rho^k / k!"""
    return (rh ** m / math.factorial(m)) / sum(rh ** k / math.factorial(k) for k in range(m + 1))


def agents_needed(lam, Ts, target):
    """Same do-while shape as the M/M/inf capacity planning program (Lecture 7 slide 40)."""
    rh = lam * Ts
    m = 0
    while True:                               # do
        m += 1
        EB = erlang_b(m, rh)
        if not EB > target:                   # while (E_B > target)
            break
    return m, EB, erlang_b(m - 1, rh)
