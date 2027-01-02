//! Benchmarks for the hot paths: LRTDP trials on a corridor SSP, LRTDP against the bounded
//! RTDP variants on a noisy corridor, LAO* against iLAO* and CG-iLAO*, POMCP simulations
//! and DESPOT explorations on Tiger, DESPOT explorations on `RockSample`, tree reuse between
//! decisions, the particle filter, and the multi-objective algorithms on a bi-objective
//! corridor.

use std::hint::black_box;

use criterion::Criterion;
use rand_core::Rng;
use stochastic_search::{
    BeliefFilter, BrtdpConfig, Config, Despot, DespotConfig, FrtdpConfig, Limits, Mdp, MoMdp,
    Objectives, Pomcp, PomcpConfig, Pomdp, RolloutPolicy, SplitMix64, Step, UniformRandom,
    VpiRtdpConfig, Zero, ZeroVector, brtdp, cg_ilao_star, despot, frtdp, heuristic_fn, ilao_star,
    imolao_star, lao_star, lrtdp, mo_value_iteration, molao_star, molrtdp, pomcp, unit_interval,
    update_belief, vpi_rtdp,
};

/// Runs every benchmark in this file with criterion's command-line flags.
fn main() {
    let mut criterion = Criterion::default().configure_from_args();

    bench_lrtdp(&mut criterion);
    bench_bounded(&mut criterion);
    bench_lao(&mut criterion);
    bench_pomcp(&mut criterion);
    bench_despot(&mut criterion);
    bench_rock_sample(&mut criterion);
    bench_reuse(&mut criterion);
    bench_belief(&mut criterion);
    bench_mo(&mut criterion);
    criterion.final_summary();
}

/// A corridor of 1000 cells; each step costs 1 and slips back in place with probability 0.2.
struct Corridor;

impl Mdp for Corridor {
    type State = u32;
    type Action = ();

    fn actions(&self, _state: &u32, mut emit: impl FnMut((), f64)) {
        emit((), 1.0);
    }

    fn outcomes(&self, state: &u32, _action: &(), mut emit: impl FnMut(u32, f64)) {
        emit(state + 1, 0.8);
        emit(*state, 0.2);
    }
}

/// LRTDP solving the corridor from scratch with the blind heuristic.
fn bench_lrtdp(criterion: &mut Criterion) {
    criterion.bench_function("lrtdp corridor 1000", |bencher| {
        bencher.iter(|| {
            let solution = lrtdp(
                &Corridor,
                0,
                &|state: &u32| *state == 1000,
                Zero,
                Config::default(),
            )
            .expect("valid input");

            black_box(solution.initial_value())
        });
    });
}

/// A noisy corridor of 200 cells: each step costs 1, moves on with probability 0.6, stays
/// with 0.2 and slips back one cell with 0.2 (staying put at cell 0).
struct NoisyCorridor;

impl Mdp for NoisyCorridor {
    type State = u32;
    type Action = ();

    fn actions(&self, _state: &u32, mut emit: impl FnMut((), f64)) {
        emit((), 1.0);
    }

    fn outcomes(&self, state: &u32, _action: &(), mut emit: impl FnMut(u32, f64)) {
        emit(state + 1, 0.6);
        emit(*state, 0.2);
        emit(state.saturating_sub(1), 0.2);
    }
}

/// LRTDP, BRTDP, FRTDP and VPI-RTDP on the noisy corridor with the blind lower bound; the
/// bounded ones get the upper bound `2.5 * distance + 1` (the walk drifts forward by at
/// least 0.4 cells per step).
fn bench_bounded(criterion: &mut Criterion) {
    let goal = |state: &u32| *state == 200;
    let upper = || heuristic_fn(|state: &u32| Some(2.5 * f64::from(200 - state) + 1.0));
    let mut group = criterion.benchmark_group("noisy corridor 200");
    group.bench_function("lrtdp", |bencher| {
        bencher.iter(|| {
            let solution = lrtdp(&NoisyCorridor, 0, &goal, Zero, Config::default());
            black_box(solution.expect("valid input").initial_value())
        });
    });
    group.bench_function("brtdp", |bencher| {
        bencher.iter(|| {
            let config = BrtdpConfig::default();
            let solution = brtdp(&NoisyCorridor, 0, &goal, Zero, upper(), config);
            black_box(solution.expect("valid input").initial_value())
        });
    });
    group.bench_function("frtdp", |bencher| {
        bencher.iter(|| {
            let config = FrtdpConfig::default();
            let solution = frtdp(&NoisyCorridor, 0, &goal, Zero, upper(), config);
            black_box(solution.expect("valid input").initial_value())
        });
    });
    group.bench_function("vpi-rtdp", |bencher| {
        bencher.iter(|| {
            let config = VpiRtdpConfig::default();
            let solution = vpi_rtdp(&NoisyCorridor, 0, &goal, Zero, upper(), config);
            black_box(solution.expect("valid input").initial_value())
        });
    });
    group.finish();
}

/// The Tiger problem: the state is `true` if the tiger is behind the left door; actions are
/// listen (0), open left (1) and open right (2).
struct Tiger;

impl Pomdp for Tiger {
    type State = bool;
    type Action = u8;
    type Observation = Option<bool>;

    fn actions(&self, mut emit: impl FnMut(u8)) {
        emit(0);
        emit(1);
        emit(2);
    }

    fn step<R: Rng + ?Sized>(
        &self,
        left: &bool,
        action: &u8,
        rng: &mut R,
    ) -> Step<bool, Option<bool>> {
        if *action == 0 {
            let correct = unit_interval(rng) < 0.85;
            return Step::new(*left, Some(*left == correct), -1.0);
        }

        let reward = if (*action == 1) == *left {
            -100.0
        } else {
            10.0
        };

        Step::new(unit_interval(rng) < 0.5, None, reward)
    }
}

/// Classic LAO*, iLAO* and CG-iLAO* on the noisy corridor with the blind heuristic.
fn bench_lao(criterion: &mut Criterion) {
    let goal = |state: &u32| *state == 200;
    let mut group = criterion.benchmark_group("noisy corridor 200, solution graphs");
    group.bench_function("lao*", |bencher| {
        bencher.iter(|| {
            let solution = lao_star(&NoisyCorridor, 0, &goal, Zero, Config::default());
            black_box(solution.expect("valid input").initial_value())
        });
    });
    group.bench_function("ilao*", |bencher| {
        bencher.iter(|| {
            let solution = ilao_star(&NoisyCorridor, 0, &goal, Zero, Config::default());
            black_box(solution.expect("valid input").initial_value())
        });
    });
    group.bench_function("cg-ilao*", |bencher| {
        bencher.iter(|| {
            let solution = cg_ilao_star(&NoisyCorridor, 0, &goal, Zero, Config::default());
            black_box(solution.expect("valid input").initial_value())
        });
    });
    group.finish();
}

/// Two Tiger decisions (listen, hear left) with 5 000 simulations or 100 explorations each:
/// with the tree kept by `advance`, and with a fresh planner for the second decision.
fn bench_reuse(criterion: &mut Criterion) {
    let pomcp_config = PomcpConfig::default()
        .with_exploration(110.0)
        .with_max_depth(60)
        .with_budget(Limits {
            max_trials: Some(5_000),
            ..PomcpConfig::DEFAULT_LIMITS
        });
    let despot_config = DespotConfig::default()
        .with_scenarios(200)
        .with_max_depth(40)
        .with_budget(Limits {
            max_trials: Some(100),
            ..DespotConfig::DEFAULT_LIMITS
        });
    let heard_left = [true, true, true, true, true, true, false];

    let mut group = criterion.benchmark_group("tiger two decisions");
    group.bench_function("pomcp kept tree", |bencher| {
        bencher.iter(|| {
            let mut planner = Pomcp::new(&Tiger, Listen, pomcp_config).expect("valid");
            planner.plan(&[true, false]).expect("valid");
            planner.advance(&0, &Some(true));
            black_box(planner.plan(&heard_left).expect("valid").value)
        });
    });
    group.bench_function("pomcp fresh tree", |bencher| {
        bencher.iter(|| {
            let mut planner = Pomcp::new(&Tiger, Listen, pomcp_config).expect("valid");
            planner.plan(&[true, false]).expect("valid");
            let mut planner = Pomcp::new(&Tiger, Listen, pomcp_config).expect("valid");
            black_box(planner.plan(&heard_left).expect("valid").value)
        });
    });
    group.bench_function("despot kept tree", |bencher| {
        bencher.iter(|| {
            let upper = |_: &bool| 200.0;
            let mut planner =
                Despot::new(&Tiger, &[true, false], Listen, upper, despot_config).expect("valid");
            planner.plan().expect("valid");
            planner.advance(&0, &Some(true)).expect("a seen history");
            black_box(planner.plan().expect("valid").value)
        });
    });
    group.bench_function("despot fresh tree", |bencher| {
        bencher.iter(|| {
            let upper = |_: &bool| 200.0;
            let mut planner =
                Despot::new(&Tiger, &[true, false], Listen, upper, despot_config).expect("valid");
            planner.plan().expect("valid");
            let mut planner =
                Despot::new(&Tiger, &heard_left, Listen, upper, despot_config).expect("valid");
            black_box(planner.plan().expect("valid").value)
        });
    });
    group.finish();
}

/// The particle filter: 10 000 particles after listening and hearing the tiger on the left.
fn bench_belief(criterion: &mut Criterion) {
    let belief: Vec<bool> = (0..10_000).map(|i| i % 2 == 0).collect();
    let filter = BeliefFilter::default()
        .with_particles(10_000)
        .with_reinvigorate(500);
    criterion.bench_function("update_belief tiger 10k particles", |bencher| {
        let mut rng = SplitMix64::new(0);
        bencher.iter(|| {
            let update = update_belief(
                &Tiger,
                &belief,
                &0,
                &Some(true),
                filter,
                &mut rng,
                |s, _| *s,
            )
            .expect("the observation is possible");
            black_box(update.particles.len())
        });
    });
}

/// The usual Tiger rollout policy: always listen.
struct Listen;

impl RolloutPolicy<bool> for Listen {
    fn action<R: Rng + ?Sized>(&mut self, _state: &bool, _actions: usize, _rng: &mut R) -> usize {
        0
    }
}

/// 10 000 POMCP simulations from the uniform Tiger belief.
fn bench_pomcp(criterion: &mut Criterion) {
    let config = PomcpConfig::default()
        .with_exploration(110.0)
        .with_max_depth(60)
        .with_budget(Limits {
            max_trials: Some(10_000),
            ..PomcpConfig::DEFAULT_LIMITS
        });

    criterion.bench_function("pomcp tiger 10k simulations", |bencher| {
        bencher.iter(|| {
            let plan = pomcp(&Tiger, &[true, false], Listen, config).expect("valid input");

            black_box(plan.value)
        });
    });
}

/// 200 DESPOT explorations with 200 scenarios from the uniform Tiger belief.
fn bench_despot(criterion: &mut Criterion) {
    let config = DespotConfig::default()
        .with_scenarios(200)
        .with_max_depth(40)
        .with_budget(Limits {
            max_trials: Some(200),
            ..DespotConfig::DEFAULT_LIMITS
        });

    criterion.bench_function("despot tiger 200 explorations", |bencher| {
        bencher.iter(|| {
            let plan = despot(&Tiger, &[true, false], Listen, |_: &bool| 200.0, config)
                .expect("valid input");

            black_box(plan.value)
        });
    });
}

/// A `RockSample` state: the rover's cell and the hidden quality of the rocks.
#[derive(Debug, Clone, Copy)]
struct Rover {
    /// Column, below the grid size until the rover leaves east.
    x: u8,
    /// Row, below the grid size.
    y: u8,
    /// Bit `i` is set while rock `i` is good and not sampled yet.
    good: u16,
}

/// `RockSample(n, k)` (Smith and Simmons 2004): a rover on an `n` by `n` grid earns 10 per
/// good rock sampled and for leaving east, and loses 10 per bad rock. Checking a rock reads
/// its quality with a noise that grows with the distance.
///
/// Actions `0..4` move east, west, north and south (walls block), `4` samples, and `5 + i`
/// checks rock `i`. Sampling an empty cell costs 100.
struct RockSample {
    /// The grid size `n`, at most `16`.
    size: u8,
    /// The cells of the `k` rocks, at most `16`.
    rocks: Vec<(u8, u8)>,
    /// The probability of a correct reading per cell (row by row) and rock.
    accuracy: Vec<f64>,
}

impl RockSample {
    /// An instance with `k` rocks on distinct cells drawn from a fixed seed.
    fn new(size: u8, k: usize) -> Self {
        let mut rng = SplitMix64::new(99);
        let mut coordinate = || u8::try_from(rng.next_u64() % u64::from(size)).expect("small");
        let mut rocks = Vec::new();
        while rocks.len() < k {
            let cell = (coordinate(), coordinate());
            if !rocks.contains(&cell) {
                rocks.push(cell);
            }
        }

        let cells = (0..size).flat_map(|y| (0..size).map(move |x| (x, y)));
        let accuracy = cells
            .flat_map(|(x, y)| {
                rocks
                    .iter()
                    .map(move |&rock| reading_accuracy((x, y), rock))
            })
            .collect();

        Self {
            size,
            rocks,
            accuracy,
        }
    }

    /// The uniform belief over the rocks' qualities, with the rover at the west edge.
    fn belief(&self) -> Vec<Rover> {
        let y = self.size / 2;

        (0..1_u16 << self.rocks.len())
            .map(|good| Rover { x: 0, y, good })
            .collect()
    }

    /// An upper bound on the discounted return: every good rock sampled as early as the
    /// rover can reach it, and the earliest exit.
    fn upper(&self, rover: Rover) -> f64 {
        let reward_after = |steps: u8| 10.0 * 0.95_f64.powi(i32::from(steps));
        let rocks: f64 = self
            .rocks
            .iter()
            .enumerate()
            .filter(|(i, _)| rover.good >> i & 1 == 1)
            .map(|(_, &(x, y))| reward_after(rover.x.abs_diff(x) + rover.y.abs_diff(y)))
            .sum();

        rocks + reward_after(self.size - 1 - rover.x)
    }

    /// The result of sampling the rover's cell: its state after that, and the reward.
    fn sample(&self, rover: Rover) -> (Rover, f64) {
        let Some(rock) = self.rocks.iter().position(|&r| r == (rover.x, rover.y)) else {
            return (rover, -100.0);
        };

        let reward = if rover.good >> rock & 1 == 1 {
            10.0
        } else {
            -10.0
        };
        let good = rover.good & !(1 << rock);

        (Rover { good, ..rover }, reward)
    }
}

/// The probability of reading a rock's quality correctly: 1 next to it, halfway to chance
/// every 20 cells.
fn reading_accuracy(from: (u8, u8), rock: (u8, u8)) -> f64 {
    let (dx, dy) = (from.0.abs_diff(rock.0), from.1.abs_diff(rock.1));

    0.5 + 0.5 * (-f64::from(dx).hypot(f64::from(dy)) / 20.0).exp2()
}

impl Pomdp for RockSample {
    type State = Rover;
    type Action = usize;
    /// Whether the checked rock looks good; `None` for every other action.
    type Observation = Option<bool>;

    fn actions(&self, emit: impl FnMut(usize)) {
        (0..5 + self.rocks.len()).for_each(emit);
    }

    #[inline]
    fn step<R: Rng + ?Sized>(
        &self,
        &rover: &Rover,
        &action: &usize,
        rng: &mut R,
    ) -> Step<Rover, Option<bool>> {
        let Rover { x, y, good } = rover;
        let next = match action {
            0 if x + 1 == self.size => return Step::new(rover, None, 10.0).terminal(),
            0 => Rover { x: x + 1, ..rover },
            1 => Rover {
                x: x.saturating_sub(1),
                ..rover
            },
            2 => Rover {
                y: y.saturating_sub(1),
                ..rover
            },
            3 => Rover {
                y: (y + 1).min(self.size - 1),
                ..rover
            },
            4 => {
                let (next, reward) = self.sample(rover);
                return Step::new(next, None, reward);
            }
            check => {
                let rock = check - 5;
                let cell = usize::from(y) * usize::from(self.size) + usize::from(x);
                let correct = unit_interval(rng) < self.accuracy[cell * self.rocks.len() + rock];
                let reading = (good >> rock & 1 == 1) == correct;
                return Step::new(rover, Some(reading), 0.0);
            }
        };

        Step::new(next, None, 0.0)
    }
}

/// The usual `RockSample` default policy: drive east until the rover leaves the grid.
struct East;

impl RolloutPolicy<Rover> for East {
    fn action<R: Rng + ?Sized>(&mut self, _state: &Rover, _actions: usize, _rng: &mut R) -> usize {
        0
    }
}

/// 60 DESPOT explorations with 500 scenarios on `RockSample`, with the policy that drives
/// east (its steps draw no random numbers) and with the uniform one.
fn bench_rock_sample(criterion: &mut Criterion) {
    let config = DespotConfig::default()
        .with_max_depth(20)
        .with_budget(Limits {
            max_trials: Some(60),
            ..DespotConfig::DEFAULT_LIMITS
        });

    let mut group = criterion.benchmark_group("despot rock sample 60 explorations");
    group.sample_size(10);
    for (size, rocks) in [(7, 8), (11, 11)] {
        let model = RockSample::new(size, rocks);
        let belief = model.belief();
        group.bench_function(format!("({size}, {rocks}) east"), |bencher| {
            bencher.iter(|| {
                let plan = despot(&model, &belief, East, |s: &Rover| model.upper(*s), config);
                black_box(plan.expect("valid input").value)
            });
        });
        group.bench_function(format!("({size}, {rocks}) uniform"), |bencher| {
            bencher.iter(|| {
                let upper = |s: &Rover| model.upper(*s);
                let plan = despot(&model, &belief, UniformRandom, upper, config);
                black_box(plan.expect("valid input").value)
            });
        });
    }

    group.finish();
}

/// A bi-objective corridor of 30 cells: `run` costs `[1, 0]` and slips back in place with
/// probability 0.5, `ride` costs `[0, 1]` and slips with probability 0.1, `walk` costs
/// `[0.6, 0.6]` and never slips. The front has a vertex per mix of the three.
struct MoCorridor;

impl MoMdp<2> for MoCorridor {
    type State = u32;
    type Action = u8;

    fn actions(&self, _state: &u32, mut emit: impl FnMut(u8, [f64; 2])) {
        emit(0, [1.0, 0.0]);
        emit(1, [0.0, 1.0]);
        emit(2, [0.6, 0.6]);
    }

    fn outcomes(&self, state: &u32, action: &u8, mut emit: impl FnMut(u32, f64)) {
        let slip = [0.5, 0.1, 0.0][usize::from(*action)];
        emit(state + 1, 1.0 - slip);
        if slip > 0.0 {
            emit(*state, slip);
        }
    }
}

/// MOVI, MOLAO*, iMOLAO* and MOLRTDP on the bi-objective corridor with the blind heuristic.
fn bench_mo(criterion: &mut Criterion) {
    let goal = |state: &u32| *state == 30;
    let objectives = Objectives::new([500.0, 500.0]);
    let config = Config::default().with_epsilon(1e-4);
    let mut group = criterion.benchmark_group("bi-objective corridor 30");
    group.sample_size(10);
    group.bench_function("movi", |bencher| {
        bencher.iter(|| {
            let solution = mo_value_iteration(&MoCorridor, 0, &goal, objectives, config);
            black_box(solution.expect("valid input").policies().len())
        });
    });
    group.bench_function("molao*", |bencher| {
        bencher.iter(|| {
            let solution = molao_star(&MoCorridor, 0, &goal, ZeroVector, objectives, config);
            black_box(solution.expect("valid input").policies().len())
        });
    });
    group.bench_function("imolao*", |bencher| {
        bencher.iter(|| {
            let solution = imolao_star(&MoCorridor, 0, &goal, ZeroVector, objectives, config);
            black_box(solution.expect("valid input").policies().len())
        });
    });
    group.bench_function("molrtdp", |bencher| {
        bencher.iter(|| {
            let solution = molrtdp(&MoCorridor, 0, &goal, ZeroVector, objectives, config);
            black_box(solution.expect("valid input").policies().len())
        });
    });
    group.finish();
}
