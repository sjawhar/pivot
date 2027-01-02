//! A run in which nothing changed, told without the host.
//!
//! A host needs most of its time to load itself and the project, and with nothing changed it answers what it answered in the
//! run before. So a run in which every unit was kept notes what the host answered and what the host read for that, from its
//! first moment on. The next run compares that first: where the host would read the same, it would answer the same, and the
//! engine decides with the answers of then. Where anything is another thing, or a unit would not be kept, nobody is told
//! anything, and the host starts as always.
//!
//! What the host read is for the host to say, and all of it: also its variables and arguments ([`Asked::same`]).

use incremental::ability::Ability;
use incremental::drive::{Now, status};
use incremental::engine::Engine;
use incremental::hidden::{Hidden, Key};
use incremental::message::{Answer, Do, Given, Handed, Question};
use incremental::plugin::{Event, Plugin};
use incremental::store::{Maker, Store, key_for_look, key_in};
use incremental::world::World;
use incremental::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime};

/// What a run was asked in which nothing changed, and what its host answered.
#[derive(Serialize, Deserialize)]
pub struct Asked {
    /// What has to be the same before anything is compared: the arguments and the variables of the host, say. The note has a
    /// digest of them, as no value goes into it.
    pub same: Vec<String>,
    pub store: PathBuf,
    pub root: PathBuf,
    pub wanted: Vec<String>,
    pub given: Vec<String>,
    pub accepted: Vec<String>,
    pub command: Vec<String>,
    /// The variables that hold no secret ([`World::hiding`]).
    #[serde(default)]
    pub plain: Vec<String>,
    /// The file in which the host keeps the stamps of the files that were read, where it names one ([`Store::keep_stamps_in`]).
    #[serde(default)]
    pub stamps: Option<PathBuf>,
    pub name: String,
    pub version: String,
    /// What the host hears and checks ([`Plugin::abilities`]). The next run may be of a host with more of them, so that one says in
    /// [`Asked::same`] which program it is.
    #[serde(default)]
    pub abilities: Vec<Ability>,
    pub takes: usize,
    pub answers: Vec<(Question, Given)>,
    /// What the host wants back, such as what it says of such a run.
    pub said: String,
}

#[derive(Serialize, Deserialize)]
struct Note {
    asked: Asked,
    /// What the host read, with what its answers rest on.
    read: Vec<(Question, Answer)>,
}

/// The host of the run that made the note.
struct Noted<'a> {
    note: &'a Asked,
    answers: HashMap<&'a Question, &'a Given>,
}

fn not_noted() -> Error {
    Error::new("the host of the run before was not asked this")
}

impl Plugin for Noted<'_> {
    fn name(&self) -> &str {
        &self.note.name
    }

    fn version(&self) -> &str {
        &self.note.version
    }

    fn abilities(&self) -> Vec<Ability> {
        self.note.abilities.clone()
    }

    fn takes(&self) -> usize {
        self.note.takes
    }

    fn ended(&self) -> u64 {
        0
    }

    fn answer(
        &mut self,
        _: Option<&str>,
        questions: Vec<Question>,
        _: Vec<Handed>,
    ) -> Result<Vec<Given>> {
        let answer = |question| {
            self.answers
                .get(question)
                .map(|given| (*given).clone())
                .ok_or_else(not_noted)
        };
        questions.iter().map(answer).collect()
    }

    fn start(&mut self, _: u64, _: Vec<Do>) -> Result<()> {
        Err(not_noted())
    }

    fn event(&mut self, _: Option<Instant>) -> Result<Option<Event>> {
        Err(not_noted())
    }

    fn restart(&mut self) -> Result<()> {
        Err(not_noted())
    }
}

/// The digest of what has to be the same.
fn digest_of(same: &[String], key: &Key) -> Vec<String> {
    vec![Hidden::new(key.clone(), Vec::new()).value("", &format!("{same:?}"))]
}

fn open(asked: &Asked, key: Key) -> Result<(World, Store)> {
    let command = asked.command.iter().map(OsString::from).collect();
    let world = World::new(asked.root.clone())
        .accepting(asked.accepted.clone())
        .starting(Some(asked.given.clone()), command)
        .hiding(Some(key), asked.plain.clone());
    let mut store = Store::open_to_run(&asked.store)?;
    if let Some(path) = &asked.stamps {
        store.keep_stamps_in(path.clone());
    }
    Ok((world, store))
}

/// Notes this run. False where something that its host read since `then` can have changed.
pub fn note(
    path: &Path,
    mut asked: Asked,
    key: Option<Key>,
    mut read: Vec<Question>,
    then: Instant,
    at: SystemTime,
) -> Result<bool> {
    if !asked.command.is_empty() {
        return Err(Error::new(
            "a host that starts its units by a command can note nothing: its arguments would stand in the note",
        ));
    }
    for (_, given) in &mut asked.answers {
        if let Given::Full(full) = given {
            read.extend(full.rests_on.iter().cloned());
            // Nobody reads it where nothing changed, and it can show a value.
            full.text = None;
        }
    }
    read.sort();
    read.dedup();
    let key = key.map_or_else(|| key_in(&asked.store), Ok)?;
    asked.same = digest_of(&asked.same, &key);
    let (world, store) = open(&asked, key)?;
    let _lock = world.lock()?;
    let engine = Engine::new(world, store, None, Maker::default())?;
    engine.share_looks();
    let read = engine.as_read(then, at, read)?;
    let known: Vec<(Question, Answer)> = read
        .iter()
        .filter_map(|(question, answer)| Some((question.clone(), answer.clone()?)))
        .collect();
    if known.len() < read.len() {
        return Ok(false);
    }
    let text = serde_json::to_vec(&Note { asked, read: known })
        .map_err(|error| Error::new(error.to_string()))?;
    let draft = path.with_extension(format!("{}", std::process::id()));
    std::fs::write(&draft, text)
        .and_then(|()| std::fs::rename(&draft, path))
        .map_err(|error| Error::new(format!("{}: {error}", path.display())))?;
    Ok(true)
}

/// What the run that made this note said, where each unit would be kept now too.
pub fn unchanged(path: &Path, same: &[String], key: Option<Key>) -> Result<Option<String>> {
    let Ok(text) = std::fs::read(path) else {
        return Ok(None);
    };
    let Ok(Note { asked: note, read }) = serde_json::from_slice(&text) else {
        return Ok(None);
    };
    if !note.store.is_dir() {
        return Ok(None);
    }
    // A look: a store whose key is gone holds nothing that the key of a run could tell, and none is made here.
    let key = key.map_or_else(|| key_for_look(&note.store), Ok)?;
    if note.same != digest_of(same, &key) {
        return Ok(None);
    }
    let (world, store) = open(&note, key)?;
    let _lock = world.lock()?;
    let mut plugin = Noted {
        note: &note,
        answers: note
            .answers
            .iter()
            .map(|(question, given)| (question, given))
            .collect(),
    };
    let mut engine = Engine::new(world, store, Some(&mut plugin), Maker::default())?;
    engine.share_looks();
    if !engine.are_as(&read)? {
        return Ok(None);
    }
    // An error is a question that the note has no answer for, which only comes up where something is another thing now. Or it
    // is a fault that the host will meet as well, and tell.
    let Ok(now) = status(&mut engine, &note.wanted) else {
        return Ok(None);
    };
    Ok(now
        .values()
        .all(|now| matches!(now, Now::Holds(_)))
        .then(|| note.said.clone()))
}
