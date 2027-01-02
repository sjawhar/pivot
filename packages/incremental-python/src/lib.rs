//! Trial: the engine as a module of Python. It decides and stores inside the process that calls it, and asks that process by
//! calls, with no program beside it while nothing has to run.
//!
//! What is the same as in the program: the whole library `incremental`, its order (`drive`), its store and its records. What
//! is another: [`Inside`] stands where `plugin::Program` stands, and the recorder starts with the first unit that runs.

mod contents;
mod hear;
mod unchanged;

use incremental::ability::Ability;
use incremental::clock::Clock;
use incremental::decide::{self, Decision, Failure, decide, holds};
use incremental::drive::{End, Now, drive, status_from};
use incremental::engine::{AllUnits, Engine, OwnNames};
use incremental::foreseen::{Entry, StartPut};
use incremental::hidden::Key;
use incremental::message::{
    Answer, Claim, Complete, Do, Given, Handed, Kept, Observer, PutAnswer, Question, Ran, ToPut,
    Unplaced, Use, Why,
};
use incremental::place::Below;
use incremental::plugin::{Event, OutOfDate, OwnName, Plugin, StartsLater, WithoutRun, watched};
use incremental::profile::{self, Class, Span};
use incremental::say::{because, seen};
use incremental::start::{Pipes, Plain, Start, Started, Watch, recorder};
use incremental::store::{self, Maker, Store};
use incremental::world::{self, World};
use incremental::{Error, Result};
use incremental::{accept, aside};
use pyo3::create_exception;
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};
use pythonize::{depythonize, pythonize};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::OsString;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant, SystemTime};

create_exception!(
    incremental_python,
    ReadTooEarly,
    PyRuntimeError,
    "A unit made something anew that the host had read before the run: what it was used for may have the old one."
);

/// What a host says of the units that it runs, in the words of `message::Reply`.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Said {
    Ran(Box<Ran>),
    Done(u64),
}

/// What the host is asked to run, in the words of `message::Request`.
#[derive(Serialize)]
struct Work<'a> {
    id: u64,
    units: &'a [Do],
}

/// A file's stamp as a host that has `named` hears it, with the names of `os.stat` ([`Plugin::named`]): `mode` whole, and
/// each time as seconds and nanoseconds.
#[derive(Serialize)]
struct StampTold {
    dev: u64,
    ino: u64,
    size: u64,
    mode: u32,
    mtime: (i64, i64),
    ctime: (i64, i64),
}

impl From<world::Stamp> for StampTold {
    fn from(stamp: world::Stamp) -> Self {
        let (dev, ino) = stamp.file;
        Self {
            dev,
            ino,
            size: stamp.size,
            mode: stamp.mode,
            mtime: stamp.modified,
            ctime: stamp.changed,
        }
    }
}

/// A name that the store made itself, as a host that has `named` hears it.
#[derive(Serialize)]
struct NamedTold {
    path: String,
    before: StampTold,
    after: StampTold,
}

type Times = Arc<Mutex<Option<Clock>>>;

/// Where a host says what became of the units.
#[pyclass(frozen)]
struct Sink {
    to: Mutex<Sender<Result<Said>>>,
    clock: Times,
}

#[pymethods]
impl Sink {
    /// Takes `{"ran": …}` or `{"done": …}`. An output has the time of this call, as a line has the time when it comes.
    fn say(&self, py: Python, said: Bound<PyAny>) -> PyResult<()> {
        let mut said: Said = depythonize(&said)?;
        py.detach(|| {
            if let Said::Ran(ran) = &mut said
                && let Some(clock) = self
                    .clock
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_ref()
            {
                ran.said_at = Some(clock.take(ran.outputs.values()));
            }
            let _ = self
                .to
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .send(Ok(said));
        });
        Ok(())
    }

    /// Ends the call that settles: nothing more is decided.
    fn stop(&self) {
        let _ = self
            .to
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .send(Err(Error::new("it was told to stop")));
    }
}

/// What starts the program that starts the units. The recorder is made with the first unit that runs.
enum Starter {
    Watched(Watch),
    Plain(Plain),
}

/// The process that called, as a plug-in.
struct Inside {
    host: Py<PyAny>,
    name: String,
    version: String,
    abilities: Vec<Ability>,
    takes: usize,
    /// Whether the host's `answer` takes the outputs that were put back ([`Plugin::look`]), which it says with `takes_put`.
    takes_put: bool,
    /// The number of the engine's looks, and where it put outputs since the last question ([`Plugin::look`]).
    look: (Option<u64>, Option<Vec<PathBuf>>),
    loaded: (Instant, SystemTime, Vec<Question>),
    root: PathBuf,
    from: Receiver<Result<Said>>,
    events: VecDeque<Event>,
    open: HashMap<u64, HashSet<String>>,
    ended: u64,
    /// What starts the program that starts the units, until it did: the recorder, or nobody that watches.
    starter: Option<Starter>,
    command: Vec<OsString>,
    process: Option<(Box<dyn Started>, Option<Pipes>)>,
    clock: Times,
    /// Whether the host says which units no other run in this project works on.
    claims: bool,
    /// Whether the host wants to hear of a unit that ends without a run before `settle` returns.
    hears_ends: bool,
    /// Whether the host says itself which units the next run starts ([`Plugin::starts_next_run`]).
    hears_later: bool,
    /// Whether the host says itself which results may be out of date ([`Plugin::out_of_date`]).
    hears_out_of_date: bool,
    /// Whether the host wants to hear before outputs of a unit are put back ([`Plugin::outputs_come_back`]).
    hears_put_backs: bool,
    /// Whether the host wants to hear of the names that the store made itself ([`Plugin::named`]).
    hears_names: bool,
    /// Whether the host wants to hear what an output holds that a run would put back ([`Plugin::foresees`]).
    foresees: bool,
    /// Whether the host says of each output that a run would put back whether it is put back ([`Plugin::before_put`]).
    asks_before_put: bool,
    /// Which of some units are gone, where the host says that itself ([`Plugin::gone`]).
    says_gone: Option<Py<PyAny>>,
}

/// The names in a collection of the host.
fn names(names: &Bound<PyAny>) -> PyResult<BTreeSet<String>> {
    if names.is_instance_of::<PyString>() {
        return Err(PyTypeError::new_err("one text is no collection of names"));
    }
    names.try_iter()?.map(|name| name?.extract()).collect()
}

fn python(error: impl std::fmt::Display) -> Error {
    Error::new(format!("the host: {error}"))
}

impl Inside {
    fn end(mut self) -> Result<()> {
        let _span = Span::new(Class::End);
        let Some((mut process, pipes)) = self.process.take() else {
            return Ok(());
        };
        drop(pipes);
        match process.wait()? {
            None => Ok(()),
            Some(how) => Err(Error::new(format!(
                "what starts the units ended with {how}"
            ))),
        }
    }

    fn take(&mut self, said: Said) -> Result<()> {
        let event = match said {
            Said::Ran(ran) => {
                if !self.open.values_mut().any(|units| units.remove(&ran.unit)) {
                    return Err(python(format!(
                        "it says that {} ended, which does not run",
                        ran.unit
                    )));
                }
                self.ended += 1;
                match &mut self.process {
                    Some((process, _)) => watched(
                        &mut **process,
                        &self.root,
                        &BTreeMap::new(),
                        &mut self.events,
                        *ran,
                    ),
                    None => Event::Ran(*ran),
                }
            }
            Said::Done(id) => match self.open.remove(&id) {
                None => {
                    return Err(python(format!(
                        "no request that is open has the number {id}"
                    )));
                }
                Some(units) if units.is_empty() => Event::Done(id),
                Some(units) => {
                    let units: Vec<String> = units.into_iter().collect();
                    return Err(python(format!(
                        "it did not say how these ended: {}",
                        units.join(", ")
                    )));
                }
            },
        };
        self.events.push_back(event);
        Ok(())
    }
}

impl Plugin for Inside {
    fn name(&self) -> &str {
        &self.name
    }

    fn version(&self) -> &str {
        &self.version
    }

    fn abilities(&self) -> Vec<Ability> {
        self.abilities.clone()
    }

    fn takes(&self) -> usize {
        self.takes
    }

    fn ended(&self) -> u64 {
        self.ended
    }

    fn loaded(&self) -> Option<(Instant, SystemTime, Vec<Question>)> {
        Some(self.loaded.clone())
    }

    fn reads_from(&self) -> Option<(Instant, SystemTime)> {
        Some((self.loaded.0, self.loaded.1))
    }

    fn look(&mut self, number: Option<u64>, put: Option<Vec<PathBuf>>) {
        self.look = (number, put);
    }

    fn answer(
        &mut self,
        _: Option<&str>,
        questions: Vec<Question>,
        _: Vec<Handed>,
    ) -> Result<Vec<Given>> {
        let count = questions.len();
        let span = Span::new(Class::Plugin);
        let put = self.look.1.take();
        // A host that does not take the outputs that were put back may not answer from what it read of them before. It gets
        // no number of a look for such a question, which says that nothing it kept holds, so it reads them anew.
        let number = if put.as_ref().is_some_and(|put| !put.is_empty()) && !self.takes_put {
            None
        } else {
            self.look.0
        };
        let takes_put = self.takes_put;
        let answers: Vec<Given> = Python::attach(|py| {
            let asked = {
                let _span = Span::new(Class::Text);
                pythonize(py, &questions)?
            };
            let host = self.host.bind(py);
            let answers = if takes_put {
                host.call_method1("answer", (asked, number, put))?
            } else {
                host.call_method1("answer", (asked, number))?
            };
            let _span = Span::new(Class::Text);
            PyResult::Ok(depythonize(&answers)?)
        })
        .map_err(python)?;
        drop(span);
        profile::note("requests", 1);
        if answers.len() != count {
            return Err(python(format!(
                "it gave {} answers to {count} questions",
                answers.len()
            )));
        }
        Ok(answers)
    }

    fn start(&mut self, id: u64, units: Vec<Do>) -> Result<()> {
        if let Some(starter) = self.starter.take() {
            let _span = Span::new(Class::Start);
            let mut process = match starter {
                Starter::Watched(watch) => recorder(watch)?.start(&self.command, &self.root)?,
                Starter::Plain(mut plain) => plain.start(&self.command, &self.root)?,
            };
            let pipes = process.pipes();
            self.process = Some((process, pipes));
        }
        self.open
            .insert(id, units.iter().map(|unit| unit.unit.clone()).collect());
        Python::attach(|py| {
            let work = pythonize(py, &Work { id, units: &units })?;
            self.host.bind(py).call_method1("run", (work,))?;
            PyResult::Ok(())
        })
        .map_err(python)
    }

    fn event(&mut self, until: Option<Instant>) -> Result<Option<Event>> {
        loop {
            if let Some(event) = self.events.pop_front() {
                return Ok(Some(event));
            }
            let _span = Span::new(Class::Plugin);
            let said = match until {
                None => self.from.recv().map_err(|_| RecvTimeoutError::Disconnected),
                Some(until) => self
                    .from
                    .recv_timeout(until.saturating_duration_since(Instant::now())),
            };
            match said {
                Ok(said) => self.take(said?)?,
                Err(RecvTimeoutError::Timeout) => return Ok(None),
                Err(RecvTimeoutError::Disconnected) => return Err(python("it is gone")),
            }
        }
    }

    fn claim(&mut self, units: &[&str], what: Use) -> Result<Vec<Claim>> {
        if !self.claims {
            return Ok(vec![Claim::Mine; units.len()]);
        }
        let _span = Span::new(Class::Plugin);
        let said: Vec<Claim> = Python::attach(|py| {
            let asked = (units.to_vec(), pythonize(py, &what)?);
            PyResult::Ok(depythonize(
                &self.host.bind(py).call_method1("claim", asked)?,
            )?)
        })
        .map_err(python)?;
        if said.len() != units.len() {
            return Err(python(format!(
                "it said {} times whether it has {} units",
                said.len(),
                units.len()
            )));
        }
        Ok(said)
    }

    fn leaves(&mut self, unit: &str) -> Result<bool> {
        Python::attach(|py| {
            let host = self.host.bind(py);
            if !host.hasattr("leaves")? {
                return Ok(false);
            }
            host.call_method1("leaves", (unit,))?.extract()
        })
        .map_err(python)
    }

    fn let_go(&mut self, units: &[&str]) -> Result<()> {
        if !self.claims {
            return Ok(());
        }
        let _span = Span::new(Class::Plugin);
        Python::attach(|py| {
            self.host
                .bind(py)
                .call_method1("let_go", (units.to_vec(),))
                .map(drop)
        })
        .map_err(python)
    }

    fn outputs_come_back(&mut self, units: &[&str]) -> Result<()> {
        if !self.hears_put_backs {
            return Ok(());
        }
        let _span = Span::new(Class::Plugin);
        Python::attach(|py| {
            let host = self.host.bind(py);
            units
                .iter()
                .try_for_each(|unit| host.call_method1("outputs_come_back", (*unit,)).map(drop))
        })
        .map_err(python)
    }

    fn named(&mut self, names: Vec<OwnName>) -> Result<()> {
        if !self.hears_names {
            return Ok(());
        }
        // A path that is no text is one that the host can't have looked at by that name.
        let told: Vec<NamedTold> = names
            .into_iter()
            .filter_map(|one| {
                let path = one.path.into_os_string().into_string().ok()?;
                Some(NamedTold {
                    path,
                    before: one.before.into(),
                    after: one.after.into(),
                })
            })
            .collect();
        if told.is_empty() {
            return Ok(());
        }
        let _span = Span::new(Class::Plugin);
        Python::attach(|py| {
            self.host
                .bind(py)
                .call_method1("named", (pythonize(py, &told)?,))
                .map(drop)
        })
        .map_err(python)
    }

    fn ended_without_run(&mut self, units: Vec<WithoutRun>) -> Result<()> {
        if !self.hears_ends {
            return Ok(());
        }
        let _span = Span::new(Class::Plugin);
        let units: Vec<(Told, u64)> = units
            .into_iter()
            .map(|one| {
                let took_ms = one.took.as_millis().try_into().unwrap_or(u64::MAX);
                (ended(one.unit, one.end, one.restored, None), took_ms)
            })
            .collect();
        Python::attach(|py| {
            self.host
                .bind(py)
                .call_method1("ended_without_run", (pythonize(py, &units)?,))
                .map(drop)
        })
        .map_err(python)
    }

    fn says_who_is_gone(&self) -> bool {
        self.says_gone.is_some()
    }

    fn gone(&mut self, units: &BTreeSet<String>) -> Result<BTreeSet<String>> {
        let Some(gone) = &self.says_gone else {
            return Ok(BTreeSet::new());
        };
        let _span = Span::new(Class::Plugin);
        let units: Vec<&String> = units.iter().collect();
        Python::attach(|py| names(&gone.bind(py).call1((units,))?)).map_err(python)
    }

    fn starts_next_run(&mut self, units: &[StartsLater]) -> Result<bool> {
        if !self.hears_later {
            return Ok(false);
        }
        let _span = Span::new(Class::Plugin);
        Python::attach(|py| {
            self.host
                .bind(py)
                .call_method1("starts_next_run", (pythonize(py, units)?,))
                .map(|_| true)
        })
        .map_err(python)
    }

    fn out_of_date(&mut self, units: &[OutOfDate]) -> Result<bool> {
        if !self.hears_out_of_date {
            return Ok(false);
        }
        let _span = Span::new(Class::Plugin);
        Python::attach(|py| {
            self.host
                .bind(py)
                .call_method1("out_of_date", (pythonize(py, units)?,))
                .map(|_| true)
        })
        .map_err(python)
    }

    fn foresees(
        &mut self,
        unit: &str,
        output: &str,
        entries: &[(PathBuf, Entry)],
        file: Option<&Path>,
    ) -> Result<()> {
        if !self.foresees {
            return Ok(());
        }
        let _span = Span::new(Class::Plugin);
        let files = entries
            .iter()
            .filter(|(_, entry)| !matches!(entry, Entry::Tree(..)))
            .map(|(below, _)| below.as_os_str())
            .collect::<Vec<_>>();
        Python::attach(|py| {
            self.host
                .bind(py)
                .call_method1("foresees", (unit, output, files, file.map(Path::as_os_str)))
                .map(drop)
        })
        .map_err(python)
    }

    fn before_put(&mut self, unit: &str, puts: &[ToPut]) -> Result<Option<Vec<PutAnswer>>> {
        if !self.asks_before_put {
            return Ok(None);
        }
        let _span = Span::new(Class::Plugin);
        let outputs: Vec<(&str, &std::ffi::OsStr, Option<&std::ffi::OsStr>)> = puts
            .iter()
            .map(|put| {
                (
                    put.name.as_str(),
                    put.at.as_os_str(),
                    put.file.as_deref().map(Path::as_os_str),
                )
            })
            .collect();
        Python::attach(|py| {
            let answers = self
                .host
                .bind(py)
                .call_method1("before_put", (unit, outputs))?;
            PyResult::Ok(Some(depythonize::<Vec<PutAnswer>>(&answers)?))
        })
        .map_err(python)
    }

    fn restart(&mut self) -> Result<()> {
        // Trial: the units of a host cannot be ended from here yet.
        Err(python("it cannot start anew"))
    }

    fn clock(&mut self, clock: &Clock) {
        *self.clock.lock().unwrap_or_else(PoisonError::into_inner) = Some(clock.clone());
    }
}

/// The store of the last run or look of this process that read no other stores, for the next run with the same store and plug-in
/// ([`opened_to_run`]) and for what only reads it ([`with_store_there`]). One run at a time takes it.
static KEPT: Mutex<Option<StillOpen>> = Mutex::new(None);

/// A store that stays open after its run, with the plug-in and version that it serves.
struct StillOpen {
    maker: (String, String),
    store: Store,
}

// SAFETY: a store has `Rc` and `RefCell` in it, so two threads may not use it at once, and no `Rc` that points into it may
// be held elsewhere when another thread takes it. One is kept only after its engine and all that its run gave out were
// dropped ([`settle`]): then all owners of what is in it are in it, and the mutex gives it to one thread at a time.
unsafe impl Send for StillOpen {}

/// The host's own questions of each unit that a call kept or put back, as the record it holds on has them, by the store of the
/// last call of this process that settled units there ([`settle`], [`noted_key`]): what [`noted`] says. A call replaces what
/// the one before it left for its store, and one that fails leaves nothing.
type Noted = HashMap<String, Vec<(String, String)>>;
static NOTED: Mutex<BTreeMap<PathBuf, Noted>> = Mutex::new(BTreeMap::new());

/// The key of a store in [`NOTED`]: the path that it has, where it is there, through links and from the directory of the process.
fn noted_key(store: &Path) -> PathBuf {
    store
        .canonicalize()
        .unwrap_or_else(|_| std::path::absolute(store).unwrap_or_else(|_| store.to_owned()))
}

/// The store of a run: the one that the last run of this process left ([`KEPT`]), where the path names it now
/// ([`Store::is_at`]), it is of the same plug-in and version and takes what came since ([`Store::again`]); else one opened
/// anew, as each run opened it before. A run that takes results from other stores too opens its own anew.
fn opened_to_run(asked: &Asked) -> Result<Store> {
    let kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner).take();
    if let Some(StillOpen { maker, mut store }) = kept
        && asked.keep_from.is_empty()
        && store.is_at(&asked.store)
        && maker == (asked.name.clone(), asked.version.clone())
        && store.again().is_ok()
    {
        profile::note("store_kept_open", 1);
        return Ok(store);
    }
    Store::open_to_run(&asked.store)
}

/// The store that was opened last to be read alone, with the records of each version, for the next call that reads the same
/// one ([`with_store_there`]). A host asks about one unit after another, and each file of records is read once for all.
static READ: Mutex<Option<OnlyRead>> = Mutex::new(None);

/// A store that no engine ever has.
struct OnlyRead(Store);

// SAFETY: as [`StillOpen`]: all owners of what is in the store are in it, since [`with_store_there`] gives out only what can
// go to another thread, which no `Rc` can, and the mutex gives it to one thread at a time.
unsafe impl Send for OnlyRead {}

/// Gives the store at `dir` to `with`, to be read alone: the one that the last run of this process left ([`KEPT`]), where
/// `dir` names it now ([`Store::is_at`]), it takes what came since ([`Store::again`]) and it has the records of each version
/// that are in it, as one opened to be read has them; else the one that was read last ([`READ`]), where that is so of it;
/// else one opened to be read ([`Store::open_there`]). None where no store is there.
fn with_store_there<T: Send>(dir: &Path, with: impl FnOnce(&Store) -> T) -> Result<Option<T>> {
    let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
    if kept.as_ref().is_some_and(|one| one.store.is_at(dir)) {
        if !kept.as_mut().is_some_and(|one| one.store.again().is_ok()) {
            *kept = None;
        } else if let Some(one) = kept.as_ref().filter(|one| !one.store.has_waiting()) {
            profile::note("store_kept_open", 1);
            return Ok(Some(with(&one.store)));
        }
    }
    drop(kept);
    let mut read = READ.lock().unwrap_or_else(PoisonError::into_inner);
    let serves = |one: &mut OnlyRead| one.0.is_at(dir) && one.0.again().is_ok();
    if !read.as_mut().is_some_and(serves) {
        *read = None;
        *read = Store::open_there(dir)?.map(OnlyRead);
    }
    Ok(read.as_ref().map(|one| with(&one.0)))
}

/// All that a call says, as the program gets it from its command line and from the first line of its plug-in.
struct Asked {
    does_run: bool,
    /// Whether a call that runs nothing keeps the digests of the files that it read ([`Engine::keep_digests`]).
    saves: bool,
    /// The file in which the host keeps the stamps of the files that were read, where it names one ([`Store::keep_stamps_in`]).
    stamps: Option<PathBuf>,
    store: PathBuf,
    root: PathBuf,
    wanted: Vec<String>,
    jobs: usize,
    watch: bool,
    given: Vec<String>,
    accepted: Vec<String>,
    command: Vec<OsString>,
    name: String,
    version: String,
    /// What the host says of itself in each record that this call writes ([`Maker::by`]).
    by: BTreeMap<String, String>,
    /// The names of the host's project, whose results come first ([`Engine::own_first`]).
    own: OwnNames,
    abilities: Vec<Ability>,
    /// All units of the project, where the host read the whole of it ([`Engine::has_only`]).
    all: Option<BTreeSet<String>>,
    /// The paths that units read and none makes ([`Engine::has_inputs`]).
    inputs: Vec<Below>,
    /// Who gives them once somebody needs them ([`Engine::has_inputs_of`]).
    says_inputs: Option<Py<PyAny>>,
    /// Which of some units are gone, where the host says that itself ([`Plugin::gone`]).
    says_gone: Option<Py<PyAny>>,
    /// What the host read of the project before, and since when.
    loaded: (Instant, SystemTime, Vec<Question>),
    /// Other stores whose results serve too, and to which nothing is written ([`Store::also_from`]).
    keep_from: Vec<PathBuf>,
    /// The units that take over a result of one of those stores in place of a run, with the own questions of the host whose
    /// answers change by that ([`Engine::take_over`]).
    take_over: BTreeMap<String, Vec<Question>>,
    /// The objects that no store holds, but that the host checked it can bring: a look counts them as there
    /// ([`Store::promise`]). A run is given none.
    promised: Vec<String>,
    /// With which the values of variables are hidden ([`World::hiding`]).
    key: Option<Key>,
    plain: Vec<String>,
    /// The directories of the host's own cache, whose links in place of outputs are its checkouts ([`World::checking_out`]).
    checkouts: Vec<PathBuf>,
    /// What the start of the run writes before any unit, which a status foresees ([`StartPut`]).
    start: Vec<(PathBuf, StartPut)>,
    /// The directories whose owner write bit the start of the run sets, which a status foresees.
    writable: Vec<PathBuf>,
}

/// What became of a unit: how, its name, and why.
type Told = (String, String, Reason);

/// Why, for the host: of a unit that a run would run the same as `host.run` gives, so that the host can say it in words of
/// its own, and else a text.
#[derive(Serialize)]
#[serde(untagged)]
enum Reason {
    Text(String),
    Why(Why),
    /// The outputs that a run puts back, or put back. Of a look, `elsewhere` has those of them that are not here: another
    /// place holds them, which the host promised it can bring (`promised`). It is left out where there are none.
    Restores {
        restores: Vec<String>,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        elsewhere: Vec<String>,
    },
    /// An output that can not be put in its place, or whose place can not be read.
    Unplaced {
        unplaced: Unplaced,
    },
    /// The name of the result of another store that a unit took over in place of a run, and why it ran.
    TakenOver {
        taken_over: String,
        why: String,
    },
}

fn whole(
    asked: Asked,
    host: Py<PyAny>,
    from: Receiver<Result<Said>>,
    clock: Times,
) -> Result<(Vec<Told>, Option<StillOpen>, Noted)> {
    let open = Span::new(Class::Open);
    // A look that runs nothing leaves the project as it found it: no store where none is, and no key where none is.
    let (mut store, apart) = if asked.does_run {
        (opened_to_run(&asked)?, None)
    } else {
        Store::open_for_look(&asked.store)?
    };
    // What the store stays open for, where it does ([`opened_to_run`]): also after a look, where the store was there. Who takes
    // it next makes it what one opened anew is ([`Store::again`]).
    let stays = (asked.keep_from.is_empty() && apart.is_none())
        .then(|| (asked.name.clone(), asked.version.clone()));
    // A look where no store is writes none of the host's files either.
    if let (Some(path), None) = (&asked.stamps, &apart) {
        store.keep_stamps_in(path.clone());
    }
    let _apart = apart;
    let key = match asked.key.clone() {
        None if !asked.does_run => Some(store::key_for_look(&asked.store)?),
        key => key,
    };
    for other in &asked.keep_from {
        store.also_from(other)?;
    }
    store.promise(asked.promised.iter().cloned());
    for refused in &store.refused {
        aside::tell(&format!("not used: {refused}"));
    }
    let root = asked
        .root
        .canonicalize()
        .map_err(|error| Error::new(format!("{}: {error}", asked.root.display())))?;
    let world = World::new(root)
        .accepting(asked.accepted.clone())
        .starting(Some(asked.given.clone()), asked.command.clone())
        .hiding(key, asked.plain.clone())
        .checking_out(asked.checkouts.clone());
    // A host that claims its units shuts out other runs unit by unit, and who only asks shuts out nobody.
    let claims = Python::attach(|py| host.bind(py).hasattr("claim")).map_err(python)?;
    let hears_ends =
        Python::attach(|py| host.bind(py).hasattr("ended_without_run")).map_err(python)?;
    let hears_later =
        Python::attach(|py| host.bind(py).hasattr("starts_next_run")).map_err(python)?;
    let hears_out_of_date =
        Python::attach(|py| host.bind(py).hasattr("out_of_date")).map_err(python)?;
    let hears_put_backs =
        Python::attach(|py| host.bind(py).hasattr("outputs_come_back")).map_err(python)?;
    let hears_names = Python::attach(|py| host.bind(py).hasattr("named")).map_err(python)?;
    let foresees = Python::attach(|py| host.bind(py).hasattr("foresees")).map_err(python)?;
    let asks_before_put =
        Python::attach(|py| host.bind(py).hasattr("before_put")).map_err(python)?;
    let begins = store.begins_alone()?;
    // Only who is alone here can tell what a killed engine left from what a living one is at.
    let put_back = || store.put_back(world.root());
    let (_lock, left) = if !asked.does_run {
        let alone = world.lock_if_alone()?;
        let left = alone.as_ref().map(|_| put_back()).transpose()?;
        // Not by closing it alone: a program that is being started can have it too.
        if let Some(alone) = alone {
            alone.unlock().map_err(python)?;
        }
        (None, left)
    } else if claims {
        let (lock, left) = world.lock_beside(put_back)?;
        (Some(lock), left)
    } else {
        (Some(world.lock()?), Some(put_back()?))
    };
    drop(begins);
    for (path, was) in left.unwrap_or_default() {
        aside::tell(&format!(
            "{} was changed by a check that was killed, and since; it was {}",
            path.display(),
            was.display()
        ));
    }
    let starter = if asked.command.is_empty() {
        None // the host starts the units itself
    } else if asked.watch {
        Some(Starter::Watched(Watch {
            given: asked.given,
            accepted: asked.accepted,
            stamps: store.stamps()?,
            unmarked: false,
            ..Watch::default()
        }))
    } else {
        Some(Starter::Plain(Plain {
            given: Some(asked.given),
        }))
    };
    // Once, so that every question after it costs nothing: a host says with `takes_put` that its `answer` takes the outputs
    // that were put back. One that does not say so is called with two arguments, as before.
    let takes_put = Python::attach(|py| {
        let said = host.bind(py).getattr("takes_put").ok();
        said.and_then(|said| said.extract::<bool>().ok())
            .unwrap_or(false)
    });
    let mut plugin = Inside {
        host,
        name: asked.name,
        version: asked.version,
        abilities: asked.abilities,
        takes: asked.jobs,
        takes_put,
        look: (None, None),
        loaded: asked.loaded,
        root: world.place(""),
        from,
        events: VecDeque::new(),
        open: HashMap::new(),
        ended: 0,
        starter,
        command: asked.command,
        process: None,
        clock,
        claims,
        hears_ends,
        hears_later,
        hears_out_of_date,
        hears_put_backs,
        hears_names,
        foresees,
        asks_before_put,
        says_gone: asked.says_gone,
    };
    drop(open);
    let maker = Maker {
        by: asked.by,
        ..Maker::default()
    };
    let mut engine = Engine::new(world, store, Some(&mut plugin), maker)?;
    // What a stage writes besides its outputs is not in its record, and a stage that was decided before it can have read that.
    engine.look_back();
    engine.take_over(asked.take_over);
    engine.own_first(asked.own);
    let inputs = asked.inputs;
    match asked.all {
        Some(units) => engine.has_only(AllUnits { units, inputs }),
        None => engine.has_inputs(&inputs),
    }
    if let Some(says) = asked.says_inputs {
        engine.has_inputs_of(Box::new(move || {
            let _span = Span::new(Class::Plugin);
            Python::attach(|py| Ok::<_, PyErr>(depythonize(&says.bind(py).call0()?)?))
                .map_err(python)
        }));
    }
    let told: Vec<Told> = if asked.does_run {
        let ends = drive(&mut engine, &asked.wanted, asked.jobs)?;
        let told = |(unit, end): (String, End)| {
            let restores = engine.restored(&unit);
            let taken = engine.took_over_from(&unit).map(str::to_owned);
            ended(unit, end, restores, taken)
        };
        ends.into_iter().map(told).collect()
    } else {
        let now = status_from(&mut engine, &asked.wanted, asked.start, asked.writable)?;
        if asked.saves {
            engine.keep_digests();
        }
        now.into_iter().map(|(unit, now)| is(unit, now)).collect()
    };
    for why in engine.clocks() {
        aside::tell(&format!("nothing here can be kept: {why}"));
    }
    profile::note("questions_to_the_plug_in", engine.counts().asked as u64);
    profile::note("paths_followed", engine.followed() as u64);
    profile::note("paths_looked_at", engine.paths_looked_at() as u64);
    // What `noted` says from now on: of each unit that is kept or put back, what the record that it holds on asked.
    let noted = told
        .iter()
        .filter(|(how, _, _)| matches!(how.as_str(), "kept" | "restored" | "holds" | "restores"))
        .filter_map(|(_, unit, _)| Some((unit.clone(), engine.own_notes_of_kept(unit)?)))
        .collect();
    let store = {
        let _span = profile::Span::new(profile::Class::Free);
        engine.into_store()
    };
    plugin.end()?;
    for (one, what) in accept::unfit() {
        aside::tell(&accept::unfit_line(&one, &what));
    }
    let kept = stays
        .filter(|_| store.stays_open())
        .map(|maker| StillOpen { maker, store });
    Ok((told, kept, noted))
}

/// Settles units, or says what would become of each, with the project's own process as the plug-in: `host.began(sink)` gives
/// it the way to say what became of a unit, `host.answer(questions, look, put)` gives the answers, and `host.run(work)` begins
/// to run units and comes back at once. While `look` is the same number, what the host read of the project for one answer serves
/// the others ([`Plugin::look`]); where it is `None`, nothing does. Where it is another number and `put` a list of paths, the
/// engine put outputs back there since the last question and nothing else was written; where `put` is `None`, anything can
/// have been.
///
/// `host.outputs_come_back(unit)`, where the host has it, comes right before outputs of a unit are put back, also while others
/// run. A host that notes its own writes knows by it when the engine wrote.
///
/// A host that lists a unit no more once it was settled in this call, since another run made it anew, says so with
/// `host.leaves(unit)`, where it has that method ([`Plugin::leaves`]): the unit keeps its end. Else a wanted unit that no list
/// names is an error.
///
/// `command` starts the units, and starts itself with the first one that runs. Where it is empty the host starts them, and
/// then nobody can watch. Where `watch` is true it runs under the general
/// recorder, which says what each unit used beside what the host says. Where it is false nobody watches, and a unit is kept
/// only where the host vouches for its record.
///
/// `loaded` holds questions about what the host read of the project before this call and answers from, and `loaded_since`
/// how many nanoseconds ago it began to, and the system's time then in nanoseconds. Where a unit makes one of these anew,
/// this raises `ReadTooEarly` ([`Plugin::loaded`]), with its text, that unit, what it made and the units that were restored.
/// An answer of the host is kept for a later call only where nothing that it rests on changed since `loaded_since`
/// ([`Plugin::reads_from`]).
///
/// A call that runs nothing keeps the digests of the files that it had to read, so that the next one does not read them
/// again, but where `saves` is false: a host's dry run may promise that it writes nothing.
///
/// `promised`, to a call that runs nothing, names objects by their digest that no store of it holds (neither `store` nor one
/// of `keep_from`), but whose bytes the host checked it can bring, from another machine say. What the call foresees put back
/// counts each as there and whole, so that a host does not bring the bytes of a result to say what a run would do with it.
/// Only the bytes of a file or of a program are promised: a directory needs its list in a store. A call that runs refuses
/// them: a run puts back only what a store holds, and a unit whose object did not come runs.
///
/// A call that runs nothing says to a host that has the method `foresees` what the outputs hold that a run would put back:
/// `host.foresees(unit, output, files, file)`, with the name of the output and each file and link in it by its path below
/// the place of the output, or the empty path where the output is a file. Then `file` is one with its content, which the host
/// may read and not change, and else `None`. It comes before the host is asked anything of a unit behind that one, so that a
/// host that lists a directory for an answer lists it as the run finds it.
///
/// A host that has the method `before_put` says of the outputs of a unit that the run would put back whether it does,
/// before anything of the unit is written, in a call that runs and in one that runs nothing alike: `host.before_put(unit,
/// outputs)`, with each output as `(name, path, file)`, where `file` is the store's file of what would be put there where
/// it is one file, which the host may read and not change, and else `None`, gives for each in order `"put"`, which says that
/// what stands there may go, a symbolic link too, `"link"`, which says so too and that each file of it is put there as one
/// more name of the store's file where it can be ([`PutAnswer::Link`]), `{"refuse": words}`, where nothing of the unit is put back and it fails
/// with these words ([`Unplaced`], step `"refused"`), or `{"leave": note}`, where what stands there stays as it is and the
/// unit is kept, and the note is said once as a warning of the logger `incremental`. It is asked only where an output is
/// not in its place. For a host without the method each is put back, but nothing is put over a symbolic link that stands
/// where the result has a file or a directory: the unit runs.
///
/// `checkouts` names the directories of the host's own cache. A symbolic link into one of them where an output is, which the
/// host's checkout put there, is its copy of a content: a `ran` line's output is kept as that content, and a result whose
/// output is not in its place is put back over such a link ([`World::checking_out`]).
///
/// `start` says, to a call that runs nothing, what the start of the run writes before any unit: each as `(path, what,
/// with)`, where the path is where the entry stands, through no link, and `what` is `"gone"` (it is removed, with all below
/// it), `"dir"` (a directory that holds what is given below it and nothing else), `"file"` or `"program"` (a file with the
/// bytes of the file `with`, which the owner may run where it is a program), `"link"` (a link that leads to `with`) or
/// `"writable"` (the directory there gets its owner write bit, and what is in it stays). Each unit is decided from what lies
/// there then, and the host is to answer its own questions from it too. Nothing of it is written. A call that runs refuses
/// it: its start writes before it is called.
///
/// `stamps` names the file in which the host keeps the stamps of the files that were read, for runs and for calls that run
/// nothing; the store's own are then neither read nor written. A file that is not there, can not be read or is damaged is
/// as none, and one that can not be written is not written: a stamp is only a reason not to read a file again.
///
/// `take_over` names units that may take over a result of one of the stores of `keep_from` in place of a run, each with own
/// questions of the host, as `{"own": [kind, text]}`. Each of them runs, as if it were forced. Where the result that would
/// hold if it were not is one of another store and may be taken over ([`Engine::take_over`]), `host.run` gets the unit with
/// `"take_over": {"record": name, "questions": [...]}`. The host then does not run it: it makes only what differs between
/// the two stores, and its `ran` line says `"replaced": [[question, before, after], ...]` for each of those questions, and
/// can say `"added": [[question, answer], ...]` for other own questions. Such a unit is told as `("ran", unit,
/// {"taken_over": name, "why": text})`. Where something is not as the host was told, its record is not complete. A unit
/// with no question is only forced. Each of them also gets `"found"` ([`Unforced`](incremental::message::Unforced)): how it
/// would end if it were not forced, as `status` says it but without asking the host or the store, and the newest record
/// whose answers hold in `store` (`"own"`) and in each store of `keep_from` (`"keep_from"`), each store by itself, as
/// `{"record": name, "outputs": "in_place" | "put_back"}` or `None`.
///
/// `by` is what the host says of itself in each record that this call writes, and `own` has for each key of that all names of
/// the host's project, each with its end in milliseconds since 1970 or `None`. The results of the project then come before
/// those of others on the same store ([`Engine::own_first`]).
///
/// `abilities` names what the host hears and checks that an earlier one of the same version did not, each as a dict with `name`,
/// `lacks` and `concerns` ([`Ability`]): a unit that it concerns and whose record was made without it runs once more.
///
/// `units` says which units the project has. What another one left that a record of this project (`own`) says it had is then named
/// with each call, stays, and no result is kept of a unit that looked at it ([`Engine::has_only`]). It is one of these:
/// - a collection of the names of all units, also of those that this call does not ask for, from a host that read the whole project;
/// - a function, from a host that read a part of it, or that knows some units only once another one ran. It is called at the end of
///   each pass, in the thread of this call, with a sorted list: the names of all units that have a record of this project and that the
///   pass did not settle. It gives those of them that the project certainly does not have any more, and leaves out each one of which
///   the host cannot say that. Where there is no such unit it is not called;
/// - `None`: no unit counts as gone.
///
/// `inputs` has the paths that units read and none makes, each as a text, or as `[place, path]`: what is at one of them, or
/// below it, was left by nobody, and does not go where a result is put back. A function without arguments may give that list: it is
/// called once at most, and only where a unit left something that is still there. `units` without `own` raises `ValueError`.
/// With an `own` that is empty, as the host can't read its names, no record is known to be of this project, and so nothing as left.
///
/// Gives for each unit how it ended or would end, its name, and why ([`Reason`]).
#[pyfunction]
#[pyo3(signature = (*, does_run, store, root, wanted, jobs, watch, given, accepted, command, name, version, host, loaded, loaded_since, keep_from = Vec::new(), take_over = None, promised = Vec::new(), key = None, plain = Vec::new(), saves = true, checkouts = Vec::new(), start = Vec::new(), stamps = None, by = BTreeMap::new(), own = None, abilities = None, units = None, inputs = None))]
#[expect(
    clippy::too_many_arguments,
    reason = "they are named where it is called"
)]
fn settle(
    py: Python,
    does_run: bool,
    store: PathBuf,
    root: PathBuf,
    wanted: Vec<String>,
    jobs: usize,
    watch: bool,
    given: Vec<String>,
    accepted: Vec<String>,
    command: Vec<OsString>,
    name: String,
    version: String,
    host: Py<PyAny>,
    loaded: Bound<PyAny>,
    loaded_since: (u64, u64),
    keep_from: Vec<PathBuf>,
    take_over: Option<Bound<PyAny>>,
    promised: Vec<String>,
    key: Option<Vec<u8>>,
    plain: Vec<String>,
    saves: bool,
    checkouts: Vec<PathBuf>,
    start: Vec<(PathBuf, String, Option<PathBuf>)>,
    stamps: Option<PathBuf>,
    by: BTreeMap<String, String>,
    own: Option<OwnNames>,
    abilities: Option<Bound<PyAny>>,
    units: Option<Bound<PyAny>>,
    inputs: Option<Bound<PyAny>>,
) -> PyResult<Py<PyAny>> {
    if units.is_some() && own.is_none() {
        return Err(PyValueError::new_err(
            "all units are named without the names of the project, so no record can be one of it",
        ));
    }
    let (inputs, says_inputs) = match inputs {
        Some(inputs) if inputs.is_callable() => (Vec::new(), Some(inputs.unbind())),
        Some(inputs) => (depythonize(&inputs)?, None),
        None => (Vec::new(), None),
    };
    let (all, says_gone) = match units {
        Some(units) if units.is_callable() => (None, Some(units.unbind())),
        Some(units) => (Some(names(&units)?), None),
        None => (None, None),
    };
    if does_run && !start.is_empty() {
        return Err(PyValueError::new_err(
            "a run is not told what its start writes: it writes it before the engine is called",
        ));
    }
    if does_run && !promised.is_empty() {
        return Err(PyValueError::new_err(
            "a run is given no promised objects: it puts back only what a store holds",
        ));
    }
    let mut writable = Vec::new();
    let mut puts = Vec::new();
    for (path, what, with) in start {
        let put = match (what.as_str(), with) {
            ("writable", None) => {
                writable.push(path);
                continue;
            }
            ("gone", None) => StartPut::Gone,
            ("dir", None) => StartPut::Dir,
            ("file", Some(from)) => StartPut::File(from, false),
            ("program", Some(from)) => StartPut::File(from, true),
            ("link", Some(to)) => {
                StartPut::Link(std::os::unix::ffi::OsStrExt::as_bytes(to.as_os_str()).to_vec())
            }
            (what, with) => {
                return Err(PyValueError::new_err(format!(
                    "{}: the start writes no {what:?} with {with:?}",
                    path.display()
                )));
            }
        };
        puts.push((path, put));
    }
    let began = Instant::now();
    let (since, then) = moment(loaded_since);
    let loaded = (since, then, depythonize(&loaded)?);
    profile::begin();
    let (to, from) = channel();
    let clock = Times::default();
    let sink = Sink {
        to: Mutex::new(to),
        clock: Arc::clone(&clock),
    };
    host.bind(py).call_method1("began", (sink,))?;
    // What `noted` said of this store is of the call before, which this one replaces, also where it fails.
    let noted_of = noted_key(&store);
    NOTED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .remove(&noted_of);
    let asked = Asked {
        does_run,
        saves,
        stamps,
        store,
        root,
        wanted,
        jobs,
        watch,
        given,
        accepted,
        command,
        name,
        version,
        by,
        own: own.unwrap_or_default(),
        all,
        says_gone,
        inputs,
        says_inputs,
        abilities: match abilities {
            Some(abilities) => depythonize(&abilities)?,
            None => Vec::new(),
        },
        loaded,
        keep_from,
        take_over: take_over
            .map(|take_over| depythonize(&take_over))
            .transpose()?
            .unwrap_or_default(),
        promised,
        key: key_of(key)?,
        plain,
        checkouts,
        start: puts,
        writable,
    };
    let told = py.detach(|| whole(asked, host, from, clock));
    if profile::is_on() {
        profile::write(began);
    }
    let (told, kept, noted) = told.map_err(|error| match error.early() {
        Some(early) => ReadTooEarly::new_err((
            error.to_string(),
            early.unit.clone(),
            early.read.clone(),
            early.restored.clone(),
        )),
        None => PyRuntimeError::new_err(error.to_string()),
    })?;
    let given = pythonize(py, &told).map(Bound::unbind);
    // Not before: what the run gave out can hold what is in the store ([`StillOpen`]).
    drop(told);
    if let Some(kept) = kept {
        *KEPT.lock().unwrap_or_else(PoisonError::into_inner) = Some(kept);
        // It serves who reads from now on, so the other one is only memory.
        *READ.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
    NOTED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(noted_of, noted);
    Ok(given?)
}

/// The digests of what a pickle holds and of the places of its code in the source files ([`contents::contents`]).
/// `random` holds the names that differ in each process, `is_named(name, number)` says whether a class of that name lies at
/// that address, and `places` names the directories that may lie elsewhere, one that lies in another one first.
#[pyfunction]
#[pyo3(signature = (pickle, *, random, is_named, places))]
fn pickle_digests(
    pickle: &[u8],
    random: HashSet<String>,
    is_named: Bound<PyAny>,
    places: Vec<Vec<u8>>,
) -> PyResult<(String, String)> {
    let mut is_named = |name: &str, number: u64| {
        let told = is_named.call1((name, number)).and_then(|is| is.is_truthy());
        told.map_err(|error| error.to_string())
    };
    let leaves = contents::Leaves {
        random: &random,
        is_named: &mut is_named,
        places: &places,
    };
    contents::contents(pickle, leaves).map_err(PyValueError::new_err)
}

/// What the host put, with a question of its own of this kind, into the record that each of these units holds on: the record
/// that the last call of this process that settled units of this store ([`settle`]) kept it from or put it back from. The
/// second text of the question. A unit that ran or would run, one whose record has no such question, and each where no call of
/// this process settled units of the store, is left out: a record that another run wrote since, or one that is newer and does
/// not hold, is not what was kept. It reads nothing.
#[pyfunction]
fn noted(store: PathBuf, kind: String, units: Vec<String>) -> HashMap<String, String> {
    let noted = NOTED.lock().unwrap_or_else(PoisonError::into_inner);
    let Some(of) = noted.get(&noted_key(&store)) else {
        return HashMap::new();
    };
    let text = |unit: &String| {
        let notes = of.get(unit)?;
        notes
            .iter()
            .find(|(own, _)| *own == kind)
            .map(|(_, text)| text.clone())
    };
    units
        .into_iter()
        .filter_map(|unit| text(&unit).map(|text| (unit, text)))
        .collect()
}

/// The newest record of a good run of this unit, to be carried to another machine ([`Store::packed`]), or `None`: `name` and
/// `bytes` of its file, the names of the `objects` of its outputs, the name `first` under which it is withdrawn, why it was
/// `withdrawn` here, and why no record of this store may be used (`off`). The last two are `None` where nothing forbids it.
/// The keys of the maker's `by` that `without` names do not go along ([`Store::packed_without`]).
#[pyfunction]
#[pyo3(signature = (store, unit, without = Vec::new()))]
fn packed<'py>(
    py: Python<'py>,
    store: PathBuf,
    unit: String,
    without: Vec<String>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let without: Vec<&str> = without.iter().map(String::as_str).collect();
    let found = py.detach(|| {
        with_store_there(&store, |store| store.packed_without(&unit, &without))
            .and_then(|found| found.unwrap_or(Ok(None)))
    });
    let Some(one) = found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))?
    else {
        return Ok(None);
    };
    let said = PyDict::new(py);
    said.set_item("name", one.name)?;
    said.set_item("bytes", PyBytes::new(py, &one.bytes))?;
    said.set_item("objects", one.objects.into_iter().collect::<Vec<_>>())?;
    said.set_item("first", one.first)?;
    said.set_item("withdrawn", one.withdrawn)?;
    said.set_item("off", one.off)?;
    Ok(Some(said))
}

/// The output with this name of each good run that has a record in the store: its unit, and the file of the store that has its
/// content ([`Store::outputs_named`]). Empty where there is no store.
#[pyfunction]
fn outputs_named(py: Python, store: PathBuf, name: String) -> PyResult<Vec<(String, PathBuf)>> {
    let found = py.detach(|| {
        let found = with_store_there(&store, |store| store.outputs_named(&name))?;
        Ok(found.transpose()?.unwrap_or_default().into_iter().collect())
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// Removes the records of each unit that nobody wrote or used for so many seconds, every complete record of a unit beyond
/// the `newest` newest of its plug-in and version, every record that is not complete, and the objects that nothing names any
/// more ([`Store::collect`]). How many of each it removed.
///
/// `newest` is the caller's promise about results, which can be larger than the sixteen a decision reads, and is sixteen
/// where the caller gives none. `age_s` is of the UNIT: a unit that was used within it keeps its `newest` records, however
/// old they are. The engine measures it from its own clock, which it reads once it has opened the store and holds the lock
/// of its records: a caller that measured the age from its own clock, read earlier, gets a limit that much later.
///
/// `oldest_ns`, in place of `age_s`, is the moment itself, in nanoseconds since 1970: a unit that was used at that moment or
/// after it keeps its `newest` records, and the engine reads no clock for it ([`store::Since::At`]). Then the second number
/// of each promise in `keeps` is a moment in nanoseconds since 1970 too. Give one of the two.
///
/// Where `key` is given, a record whose maker says it in `by` is kept by the promise in `keeps` for its text, as `(newest,
/// age_s)` (or `(newest, oldest_ns)`), and goes where its text has none ([`Store::collect_by`]). The others are kept by
/// `newest` and `age_s` (or `oldest_ns`).
///
/// Which files a unit had by the records that go stays known, so that no other unit is kept on such a file that still lies there. Only an
/// `age_s` of 0 with nothing that has to stay forgets that too.
///
/// `in_use` names, for a unit, results that the caller still uses ([`store::Used`]), each as a dict: `outputs`, by name with
/// their content, or `None` where the caller can't tell which result it uses, and `by`, the texts of `key` of whoever uses it.
/// The newest complete record of the unit that has the outputs stays, whatever its age and its text. Where none has them, or
/// they are `None`, every record of the unit stays whose maker says one of the texts in `by`, or no text of the key.
#[pyfunction]
#[pyo3(signature = (store, age_s = None, newest = store::LOOKED_AT, key = None, keeps = HashMap::new(), in_use = None, *, oldest_ns = None))]
#[allow(clippy::too_many_arguments)]
fn collect(
    py: Python,
    store: PathBuf,
    age_s: Option<u64>,
    newest: usize,
    key: Option<String>,
    keeps: HashMap<String, (usize, u64)>,
    in_use: Option<Bound<PyAny>>,
    oldest_ns: Option<u64>,
) -> PyResult<(usize, usize)> {
    let (since, promised_since) = limits(age_s, oldest_ns)?;
    let (keeps, in_use) = promises(key, keeps, in_use, promised_since)?;
    let found = py.detach(|| match Store::open_there(&store)? {
        Some(mut store) => {
            let gone = store.collect_by(since, newest, keeps.as_ref(), &in_use)?;
            Ok((gone.records, gone.objects))
        }
        None => Ok((0, 0)),
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// An output that a collection would take away, as [`would_collect`] gives it: its name, its unit and the file of its content.
type Goes = (String, String, PathBuf);

/// What [`collect`] with the same arguments would remove, by the same rule, and nothing is removed or written
/// ([`Store::would_collect`]): how many files of records, and each output that [`outputs_named`] gives now and would not give
/// after it ([`Goes`]). `(0, [])` where there is no store. It takes `age_s` or `oldest_ns` as [`collect`] does.
#[pyfunction]
#[pyo3(signature = (store, age_s = None, newest = store::LOOKED_AT, key = None, keeps = HashMap::new(), in_use = None, *, oldest_ns = None))]
#[allow(clippy::too_many_arguments)]
fn would_collect(
    py: Python,
    store: PathBuf,
    age_s: Option<u64>,
    newest: usize,
    key: Option<String>,
    keeps: HashMap<String, (usize, u64)>,
    in_use: Option<Bound<PyAny>>,
    oldest_ns: Option<u64>,
) -> PyResult<(usize, Vec<Goes>)> {
    let (since, promised_since) = limits(age_s, oldest_ns)?;
    let (keeps, in_use) = promises(key, keeps, in_use, promised_since)?;
    let found = py.detach(|| match Store::open_there(&store)? {
        Some(mut store) => {
            let would = store.would_collect(since, newest, keeps.as_ref(), &in_use)?;
            Ok((would.records, would.outputs.into_iter().collect()))
        }
        None => Ok((0, Vec::new())),
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// Removes the records of `units` beyond the caller's count, and nothing else ([`Store::prune`]), as a run's end does for the
/// units that it wrote. `newest` and `key` as for [`collect`]; `keeps` gives each text of the key its count alone, since no
/// unit goes for its age here, and a record whose text has none stays. `in_use` as for [`collect`]. It works on the store
/// that the last run of this process left ([`KEPT`]), where `store` names it now and it takes what came since, so that the
/// store is not read again; else on one opened anew. How many files of records went whole; 0 where there is no store.
#[pyfunction]
#[pyo3(signature = (store, units, newest = store::LOOKED_AT, key = None, keeps = HashMap::new(), in_use = None))]
fn prune(
    py: Python,
    store: PathBuf,
    units: Vec<String>,
    newest: usize,
    key: Option<String>,
    keeps: HashMap<String, usize>,
    in_use: Option<Bound<PyAny>>,
) -> PyResult<usize> {
    // The count alone: `Store::prune` reads no age
    let keeps = keeps
        .into_iter()
        .map(|(text, newest)| (text, (newest, 0)))
        .collect();
    let (keeps, in_use) = promises(key, keeps, in_use, |_| {
        store::Since::At(std::time::SystemTime::UNIX_EPOCH)
    })?;
    let units: HashSet<String> = units.into_iter().collect();
    let found = py.detach(|| {
        let mut kept = KEPT.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(one) = kept.as_mut().filter(|one| one.store.is_at(&store)) {
            if one.store.again().is_ok() {
                profile::note("store_kept_open", 1);
                return one.store.prune(&units, newest, keeps.as_ref(), &in_use);
            }
            *kept = None;
        }
        drop(kept);
        match Store::open_there(&store)? {
            Some(mut opened) => opened.prune(&units, newest, keeps.as_ref(), &in_use),
            None => Ok(0),
        }
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// The limit of [`collect`] and [`would_collect`] ([`store::Since`]), and how the second number of each promise in `keeps`
/// reads.
type Limits = (store::Since, fn(u64) -> store::Since);

/// The [`Limits`]: an age in seconds where `age_s` is given, a moment in nanoseconds since 1970 where `oldest_ns` is.
fn limits(age_s: Option<u64>, oldest_ns: Option<u64>) -> PyResult<Limits> {
    let age: fn(u64) -> store::Since = |seconds| store::Since::Age(Duration::from_secs(seconds));
    let at: fn(u64) -> store::Since =
        |nanos| store::Since::At(std::time::SystemTime::UNIX_EPOCH + Duration::from_nanos(nanos));
    match (age_s, oldest_ns) {
        (Some(seconds), None) => Ok((age(seconds), age)),
        (None, Some(nanos)) => Ok((at(nanos), at)),
        _ => Err(PyValueError::new_err("give one of age_s and oldest_ns")),
    }
}

/// The promises of [`collect`] and [`would_collect`] as the store takes them.
fn promises(
    key: Option<String>,
    keeps: HashMap<String, (usize, u64)>,
    in_use: Option<Bound<PyAny>>,
    since: fn(u64) -> store::Since,
) -> PyResult<(Option<store::Keeps>, store::InUse)> {
    let in_use: store::InUse = in_use
        .map(|in_use| depythonize(&in_use))
        .transpose()?
        .unwrap_or_default();
    let keeps = key.map(|key| store::Keeps {
        key,
        of: keeps
            .into_iter()
            .map(|(text, (newest, limit))| (text, (newest, since(limit))))
            .collect(),
    });
    Ok((keeps, in_use))
}

/// What the newest record of each of these units asked of the world, as a list in JSON of its questions without their answers.
/// Those of the host's own are left out, and so is a unit without a record.
#[pyfunction]
fn asked(py: Python, store: PathBuf, units: Vec<String>) -> PyResult<HashMap<String, String>> {
    let found = py.detach(|| {
        let found = with_store_there(&store, |store| {
            let of = |unit: &String| {
                let record = store.records(unit).first()?;
                let notes = record.notes.iter().flat_map(|list| list.iter());
                let questions = notes.map(|note| store.facts.question(*note));
                let questions: Vec<&Question> = questions
                    .filter(|question| !matches!(question, Question::Own(..)))
                    .collect();
                serde_json::to_string(&questions).ok()
            };
            units
                .into_iter()
                .filter_map(|unit| of(&unit).map(|text| (unit, text)))
                .collect::<HashMap<_, _>>()
        })?;
        Ok(found.unwrap_or_default())
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// One record as [`answered`] gives it: when it was written, who vouches that its notes are all that it rests on, and its
/// questions with the answers that its run got, those that it carries from earlier runs included.
#[derive(Serialize)]
struct Answered<'a> {
    at_ms: u64,
    observed_by: Option<Observer>,
    asked: Vec<(&'a Question, &'a Answer)>,
}

/// Every record of each of these units that a decision can use, also those beyond the newest sixteen ([`Store::older`]), the
/// newest first, as one list in JSON ([`Answered`]). The engine's own questions (`may_keep`, `asks`) are left out, the host's
/// own are not. A unit without a record is left out. A host that gives a result which no run made takes from it what the
/// newest run of the unit asked, with the answers of that run, not those of now.
#[pyfunction]
fn answered(py: Python, store: PathBuf, units: Vec<String>) -> PyResult<HashMap<String, String>> {
    let found = py.detach(|| {
        let found = with_store_there(&store, |store| {
            let of = |unit: &String| {
                let records = store.records(unit);
                if records.is_empty() {
                    return None;
                }
                let shown: Vec<Answered> = records
                    .iter()
                    .chain(store.older(unit))
                    .map(|record| {
                        let notes = record.notes.iter().flat_map(|list| list.iter());
                        let notes = notes.map(|note| store.facts.notes.get(*note));
                        let asked = notes
                            .map(|note| (store.facts.questions.get(note.question), &note.answer))
                            .filter(|(question, _)| {
                                !matches!(question, Question::MayKeep(_) | Question::Asks(_))
                            })
                            .collect();
                        Answered {
                            at_ms: record.at_ms,
                            observed_by: record.observed_by,
                            asked,
                        }
                    })
                    .collect();
                serde_json::to_string(&shown).ok()
            };
            units
                .into_iter()
                .filter_map(|unit| of(&unit).map(|text| (unit, text)))
                .collect::<HashMap<_, _>>()
        })?;
        Ok(found.unwrap_or_default())
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// Today's answers to these questions about the world under `root`, as a decision gets them, in the form of [`answered`]: a
/// text, `false` where nothing is there, `null` where it is not known or is no question of the world. The values of
/// variables are hidden with the host's `key`, else with the key of the store at `store`, else with a key that nobody has. A
/// host that carries a run's answers into a record compares them with these and names each one that changed since.
#[pyfunction]
#[pyo3(signature = (root, questions, *, key = None, plain = Vec::new(), store = None))]
fn answers_now(
    py: Python,
    root: PathBuf,
    questions: Bound<PyAny>,
    key: Option<Vec<u8>>,
    plain: Vec<String>,
    store: Option<PathBuf>,
) -> PyResult<String> {
    let key = key_of(key)?;
    let questions: Vec<Question> = depythonize(&questions)?;
    let found = py.detach(|| {
        let key = match (key, store) {
            (Some(key), _) => Some(key),
            (None, Some(store)) => with_store_there(&store, Store::key)?.transpose()?,
            (None, None) => None,
        };
        let root = root
            .canonicalize()
            .map_err(|error| Error::new(format!("{}: {error}", root.display())))?;
        let world = World::new(root).hiding(key, plain);
        let answers: Vec<Answer> = questions
            .iter()
            .map(|question| world.answer(question).unwrap_or(Answer::Unknown))
            .collect();
        serde_json::to_string(&answers).map_err(|error| Error::new(error.to_string()))
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// A result that a host has for a unit, and what it rests on.
#[derive(Deserialize)]
struct Held {
    /// Why it may not be used, whatever is found today.
    #[serde(default)]
    excluded: Option<String>,
    /// Each question with the answer that its run had, in the order in which a reason is looked for.
    asked: Vec<(Question, Answer)>,
}

/// Which of these results holds today, by the engine's rule ([`incremental::decide`]): the first of `held` with which nothing
/// is wrong. `today` has the answers of now that the host gives: to all of its own questions, so that one that only the
/// result or only today has is another answer, and to any other that it knows in its own form, such as a file that it has
/// hashed. The engine answers the rest. Gives JSON: `{"use": place}`, or for the first result `{"excluded": why}` or
/// `{"changed": [[question, then, now], ...]}` with each change in the order of its questions, or `{}` where there is none.
#[pyfunction]
#[pyo3(signature = (root, held, today, *, key = None, plain = Vec::new()))]
fn holds_now(
    py: Python,
    root: PathBuf,
    held: &str,
    today: &str,
    key: Option<Vec<u8>>,
    plain: Vec<String>,
) -> PyResult<String> {
    let key = key_of(key)?;
    let wrong = |error: serde_json::Error| PyValueError::new_err(error.to_string());
    let held: Vec<Held> = serde_json::from_str(held).map_err(wrong)?;
    let today: Vec<(Question, Answer)> = serde_json::from_str(today).map_err(wrong)?;
    let said = py.detach(|| {
        let world = World::new(root).hiding(key, plain);
        match decide(held.iter().map(|one| decide::Entry {
            excluded: one.excluded.clone(),
            changed: || Some(changed_answers(one, &today, &world)).filter(|all| !all.is_empty()),
        })) {
            Decision::Reuse(place) => serde_json::json!({ "use": place }),
            Decision::Run(None) => serde_json::json!({}),
            Decision::Run(Some(Failure::Excluded(why))) => serde_json::json!({ "excluded": why }),
            Decision::Run(Some(Failure::Changed(all))) => serde_json::json!({ "changed": all }),
        }
    });
    Ok(said.to_string())
}

/// Each question with another answer now than in `held`, and both answers.
fn changed_answers(
    held: &Held,
    today: &[(Question, Answer)],
    world: &World,
) -> Vec<(Question, Answer, Answer)> {
    let given: HashMap<&Question, &Answer> =
        today.iter().map(|(asked, now)| (asked, now)).collect();
    let then: HashSet<&Question> = held.asked.iter().map(|(asked, _)| asked).collect();
    let now = |asked: &Question| match (given.get(asked), asked) {
        (Some(now), _) => (*now).clone(),
        (None, Question::Own(..)) => Answer::Absent,
        (None, _) => world.answer(asked).unwrap_or(Answer::Unknown),
    };
    let of_then = held
        .asked
        .iter()
        .map(|(asked, then)| (asked, then.clone(), now(asked)));
    let of_now = today
        .iter()
        .filter(|(asked, _)| matches!(asked, Question::Own(..)) && !then.contains(asked))
        .map(|(asked, now)| (asked, Answer::Absent, now.clone()));
    of_then
        .chain(of_now)
        .filter(|(_, then, now)| !holds(then, now))
        .map(|(asked, then, now)| (asked.clone(), then, now))
        .collect()
}

/// When the user gave the result of each of these units, in milliseconds since 1970, where its newest record is of no run
/// (`"observed_by": "user"`). Each other unit is left out.
#[pyfunction]
fn given_by_hand(py: Python, store: PathBuf, units: Vec<String>) -> PyResult<HashMap<String, u64>> {
    let found = py.detach(|| {
        let found = with_store_there(&store, |store| {
            let of = |unit: &String| {
                let record = store.records(unit).first()?;
                (record.observed_by == Some(Observer::User)).then_some(record.at_ms)
            };
            let units = units.into_iter();
            units
                .filter_map(|unit| of(&unit).map(|at| (unit, at)))
                .collect::<HashMap<_, _>>()
        })?;
        Ok(found.unwrap_or_default())
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// The words of `complete` of the newest record of each of these units, where that record says that something may be
/// missing: those that the host gave, or the engine's where it found the gap itself. A unit whose newest record says that
/// nothing is missing, or that has no record, is left out.
#[pyfunction]
fn incomplete(py: Python, store: PathBuf, units: Vec<String>) -> PyResult<HashMap<String, String>> {
    let found = py.detach(|| {
        let found = with_store_there(&store, |store| {
            let of = |unit: &String| match &store.records(unit).first()?.complete {
                Complete::No(missing) => Some(missing.why.clone()),
                Complete::Yes | Complete::Unsaid => None,
            };
            let units = units.into_iter();
            units
                .filter_map(|unit| of(&unit).map(|why| (unit, why)))
                .collect::<HashMap<_, _>>()
        })?;
        Ok(found.unwrap_or_default())
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// Whether the outputs of the newest record of each of these units are in their places as that run left them, also where the
/// unit has to run for another reason. A unit without a record is left out.
#[pyfunction]
fn outputs_in_place(
    py: Python,
    store: PathBuf,
    root: PathBuf,
    units: Vec<String>,
) -> PyResult<HashMap<String, bool>> {
    let found = py.detach(|| {
        let found = with_store_there(&store, |store| {
            let world = World::new(root);
            let of = |unit: &String| {
                let record = store.records(unit).first()?;
                let has = |kept: &Kept| match kept {
                    Kept::Path(path, content) => matches!(world.has(path, content), Ok(true)),
                    Kept::Text(_) => true,
                };
                Some(record.outputs.values().all(has))
            };
            let units = units.into_iter();
            units
                .filter_map(|unit| of(&unit).map(|is| (unit, is)))
                .collect::<HashMap<_, _>>()
        })?;
        Ok(found.unwrap_or_default())
    });
    found.map_err(|error: Error| PyRuntimeError::new_err(error.to_string()))
}

/// Names files that this process never opens from now on: those of a database that the host has open ([`world::never_open`]).
#[pyfunction]
fn never_open(paths: Vec<PathBuf>) {
    paths.into_iter().for_each(world::never_open);
}

/// The files whose content was read here since the last call; the first call gives none ([`world::files_read`]).
#[pyfunction]
fn files_read() -> Vec<PathBuf> {
    world::files_read()
}

/// The digest of a file's bytes, read as the engine reads each file: this process loses no lock of `fcntl(2)` by it, as it
/// does when it opens the file itself and closes it. `None` where the file is there and was not read ([`world::never_open`]),
/// and with `unwritten` also where somebody has it open for writing. A read that fails raises what Python's own read of
/// `path` raises ([`os_error`]).
#[pyfunction]
#[pyo3(signature = (path, *, unwritten = false))]
fn file_digest(py: Python, path: PathBuf, unwritten: bool) -> PyResult<Option<String>> {
    let read = || {
        if unwritten {
            world::Object::File(&path).digest()
        } else {
            world::copy(&path, None)
        }
    };
    match py.detach(read) {
        Err(error) if error.kind() == ErrorKind::ResourceBusy => Ok(None),
        Err(error) => Err(os_error(py, error, &path)),
        Ok(found) => Ok(Some(found)),
    }
}

/// `error`, met reading `path`, as Python's own read of it raises it: `OSError(errno, strerror, path)`, which Python makes
/// the class of that number (`IsADirectoryError` for `EISDIR`), so that the caller has the number and names the file. The
/// text of Rust's error alone (`Is a directory (os error 21)`) has neither. An error with no number of the system keeps
/// its text.
fn os_error(py: Python, error: std::io::Error, path: &Path) -> PyErr {
    let Some(number) = error.raw_os_error() else {
        return error.into();
    };
    let made = py
        .import("os")
        .and_then(|os| os.getattr("strerror")?.call1((number,)))
        .and_then(|text| py.get_type::<PyOSError>().call1((number, text, path)));
    match made {
        Ok(value) => PyErr::from_value(value),
        Err(failed) => failed,
    }
}

/// Notes a run of `settle` in which nothing ran and nothing was put back, for [`unchanged`]: `asked` is what `settle` was
/// given and what the host answered ([`unchanged::Asked`]), and `read` what the host read since `read_since`. False where
/// something that it read changed since, or can have.
#[pyfunction]
#[pyo3(signature = (path, asked, *, read, read_since, key = None))]
fn note_unchanged(
    py: Python,
    path: PathBuf,
    asked: Bound<PyAny>,
    read: Bound<PyAny>,
    read_since: (u64, u64),
    key: Option<Vec<u8>>,
) -> PyResult<bool> {
    let key = key_of(key)?;
    let (then, at) = moment(read_since);
    let (asked, read) = (depythonize(&asked)?, depythonize(&read)?);
    py.detach(|| unchanged::note(&path, asked, key, read, then, at))
        .map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// What the host said of the run that is noted at `path`, where a run now would keep every unit too. It needs no host, and
/// gives `None` where it can't tell ([`unchanged::unchanged`]).
#[pyfunction]
#[pyo3(signature = (path, same, *, key = None))]
fn unchanged_since(
    py: Python,
    path: PathBuf,
    same: Vec<String>,
    key: Option<Vec<u8>>,
) -> PyResult<Option<String>> {
    let key = key_of(key)?;
    profile::begin();
    let began = Instant::now();
    let said = py.detach(|| unchanged::unchanged(&path, &same, key));
    if profile::is_on() {
        profile::write(began);
    }
    said.map_err(|error| PyRuntimeError::new_err(error.to_string()))
}

/// The key that the host gave, which has 32 bytes.
fn key_of(bytes: Option<Vec<u8>>) -> PyResult<Option<Key>> {
    let key = |bytes: Vec<u8>| {
        Key::new(&bytes).ok_or_else(|| PyValueError::new_err("the key has not 32 bytes"))
    };
    bytes.map(key).transpose()
}

/// The moment so many nanoseconds ago, which the system's clock gave as the second number.
fn moment((age, then): (u64, u64)) -> (Instant, SystemTime) {
    let now = Instant::now();
    let since = now.checked_sub(Duration::from_nanos(age)).unwrap_or(now);
    (since, SystemTime::UNIX_EPOCH + Duration::from_nanos(then))
}

// The words of the program (`main.rs`), so that a run says the same in both forms.

fn told(how: &str, unit: String, why: String) -> Told {
    (how.to_owned(), unit, Reason::Text(why))
}

/// `restores` has the outputs that the run put back, where it did, and `taken` the result that it took over.
fn ended(unit: String, end: End, restores: Vec<String>, taken: Option<String>) -> Told {
    if let (End::Ran(why, word), Some(taken_over)) = (&end, taken) {
        let unit = word
            .as_ref()
            .map_or(unit.clone(), |word| format!("{unit} ({word})"));
        let why = because(why);
        return (
            "ran".to_owned(),
            unit,
            Reason::TakenOver { taken_over, why },
        );
    }
    match end {
        End::Kept(by) => told("kept", unit, seen(by).to_owned()),
        End::Restored(_) => (
            "restored".to_owned(),
            unit,
            Reason::Restores {
                restores,
                elsewhere: Vec::new(),
            },
        ),
        End::Ran(why, None) => told("ran", unit, because(&why)),
        End::Ran(why, Some(word)) => told("ran", format!("{unit} ({word})"), because(&why)),
        End::Failed(why, word) => told(
            "failed",
            unit,
            format!("{word}; it ran, because {}", because(&why)),
        ),
        End::CannotRun(why) => told("no run", unit, why),
        End::Unplaced(unplaced) => ("failed".to_owned(), unit, Reason::Unplaced { unplaced }),
    }
}

fn is(unit: String, now: Now) -> Told {
    match now {
        Now::Holds(by) => told("holds", unit, seen(by).to_owned()),
        Now::Restores(_, restores, elsewhere) => (
            "restores".to_owned(),
            unit,
            Reason::Restores {
                restores,
                elsewhere,
            },
        ),
        Now::Runs(why) => ("runs".to_owned(), unit, Reason::Why(why)),
        Now::Waits(need) => told("waits", unit, format!("it needs {need}")),
        Now::Unknown => told(
            "unknown",
            unit,
            "it rests on the load of the project".to_owned(),
        ),
        Now::Unplaced(unplaced) => ("unplaced".to_owned(), unit, Reason::Unplaced { unplaced }),
    }
}

/// What build this module is of: `watch`, the revision of the package `incremental_watch` that lay beside this crate when
/// it was built (`build.rs`), and `commit`, the commit that the build said it came from (`INCREMENTAL_COMMIT`), which is
/// an empty text where no build said. The module and that package decide together, and two builds of them do not fail to
/// work with each other, they answer differently: a host asks the package for its own revision
/// (`incremental_watch.revision()`), compares, and starts nothing where the two differ.
#[pyfunction]
fn revision<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let of = PyDict::new(py);
    of.set_item("watch", env!("INCREMENTAL_WATCH_REVISION"))?;
    of.set_item("commit", env!("INCREMENTAL_COMMIT"))?;
    Ok(of)
}

/// The shared object of `watch/watch.c`, compiled for this target, or `None` where it could not be: then programs that a
/// stage starts are not watched.
#[pyfunction]
fn watch_library(py: Python) -> Option<Bound<PyBytes>> {
    WATCH_LIBRARY.map(|library| PyBytes::new(py, library))
}

#[cfg(watch_library)]
const WATCH_LIBRARY: Option<&[u8]> = Some(include_bytes!(concat!(env!("OUT_DIR"), "/watch.so")));
#[cfg(not(watch_library))]
const WATCH_LIBRARY: Option<&[u8]> = None;

/// Gives a note of the engine ([`aside`]) to the logging of Python, as a warning of the logger `incremental`: the host's
/// handlers show it as they show each line of their own, with what they do to a byte that a terminal takes as a command.
/// Where Python does not take it, it goes to the error output with each such byte written as an escape.
fn logged(text: &str) {
    let taken = Python::attach(|py| {
        let logger = py
            .import("logging")?
            .call_method1("getLogger", ("incremental",))?;
        logger.call_method1("warning", ("%s", text))?;
        PyResult::Ok(())
    });
    if taken.is_err() {
        eprintln!("{}", text.escape_debug());
    }
}

/// The module.
#[pymodule]
fn incremental_python(module: &Bound<PyModule>) -> PyResult<()> {
    aside::tell_by(logged);
    module.add_class::<Sink>()?;
    module.add("ReadTooEarly", module.py().get_type::<ReadTooEarly>())?;
    // A host that answers from what it read before asks for it: a module without it would put outputs back in silence.
    module.add("TELLS_PUT_BACKS", true)?;
    module.add_function(wrap_pyfunction!(pickle_digests, module)?)?;
    module.add_function(wrap_pyfunction!(noted, module)?)?;
    module.add_function(wrap_pyfunction!(asked, module)?)?;
    module.add_function(wrap_pyfunction!(answered, module)?)?;
    module.add_function(wrap_pyfunction!(answers_now, module)?)?;
    module.add_function(wrap_pyfunction!(holds_now, module)?)?;
    module.add_function(wrap_pyfunction!(packed, module)?)?;
    module.add_function(wrap_pyfunction!(outputs_named, module)?)?;
    module.add_function(wrap_pyfunction!(collect, module)?)?;
    module.add_function(wrap_pyfunction!(would_collect, module)?)?;
    module.add_function(wrap_pyfunction!(prune, module)?)?;
    module.add_function(wrap_pyfunction!(file_digest, module)?)?;
    module.add_function(wrap_pyfunction!(given_by_hand, module)?)?;
    module.add_function(wrap_pyfunction!(incomplete, module)?)?;
    module.add_function(wrap_pyfunction!(outputs_in_place, module)?)?;
    module.add_function(wrap_pyfunction!(hear::hear_events, module)?)?;
    module.add_function(wrap_pyfunction!(never_open, module)?)?;
    module.add_function(wrap_pyfunction!(files_read, module)?)?;
    module.add_function(wrap_pyfunction!(note_unchanged, module)?)?;
    module.add_function(wrap_pyfunction!(unchanged_since, module)?)?;
    module.add_function(wrap_pyfunction!(watch_library, module)?)?;
    module.add_function(wrap_pyfunction!(revision, module)?)?;
    module.add_function(wrap_pyfunction!(settle, module)?)
}
