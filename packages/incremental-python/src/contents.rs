//! What a pickle holds, as digests that are the same for equal contents and others for others.
//!
//! A pickle also says what no reader of its value can see, and what is another thing in each process: which of two equal
//! texts are one object, the random name that cloudpickle gives each class, the order of the members of a set, which is that
//! of their hashes or their addresses, and the address in the name that pydantic gives a class. These are left out. The
//! places of the code in its source files are in a digest of their own. A path below a directory that may lie elsewhere
//! has a word for that one.

mod graph;

use incremental::world::digest;
use std::borrow::Cow;
use std::collections::HashSet;
use std::rc::Rc;

/// Whether a class of this name lies at this address of the process.
pub type IsNamed<'a> = dyn FnMut(&str, u64) -> Result<bool, String> + 'a;

/// What is the same in no two processes, or no two directories.
pub struct Leaves<'a> {
    /// The random names of classes.
    pub random: &'a HashSet<String>,
    pub is_named: &'a mut IsNamed<'a>,
    /// The directories that may lie elsewhere. Where one lies in another one, it comes first.
    pub places: &'a [Vec<u8>],
}

/// The digests of all else and of the places of its code in the source files.
pub fn contents(pickle: &[u8], leaves: Leaves) -> Result<(String, String), String> {
    let mut found = entries(pickle, leaves)?;
    if found.has_order && !put_in_order(&mut found) {
        let is_place = places_of_code(&found.entries);
        if let Some((others, lines)) = graph::written(&found.entries, &found.numbered_at, &is_place)
        {
            return Ok((digest(&others), digest(&lines)));
        }
    }
    let (others, lines) = without_lines(&found.entries);
    Ok((digest(&others), digest(&lines)))
}

/// A pickle has thousands of these and names most of them again, so a copy of one takes no memory of its own.
#[derive(Clone)]
enum Entry<'p> {
    /// A text as the pickle has it. It is written as one of a single part.
    Whole(&'p [u8]),
    /// A text in parts: what stands there, or the number of a place.
    Text(Rc<[Part<'p>]>),
    /// A name in a module, as the bytes of both.
    Name(Rc<Vec<u8>>),
    Bytes(&'p [u8]),
    /// What the pickle numbered and is none of those, by the order in which it came.
    Again(u64),
    /// Each other operation, with its argument.
    Other(u8, &'p [u8]),
}

enum Part<'p> {
    Is(Cow<'p, [u8]>),
    Place(u8),
}

impl Entry<'_> {
    /// Adds this to `to`, so that no other list of entries gives the same bytes.
    fn write(&self, to: &mut Vec<u8>) {
        let sized = |to: &mut Vec<u8>, kind: u8, bytes: &[u8]| {
            to.push(kind);
            to.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
            to.extend_from_slice(bytes);
        };
        match self {
            Self::Whole(text) => {
                to.push(b't');
                to.extend_from_slice(&1_u64.to_le_bytes());
                sized(to, b'i', text);
            }
            Self::Text(parts) => {
                to.push(b't');
                to.extend_from_slice(&(parts.len() as u64).to_le_bytes());
                for part in parts.iter() {
                    match part {
                        Part::Is(text) => sized(to, b'i', text),
                        Part::Place(number) => to.extend_from_slice(&[b'p', *number]),
                    }
                }
            }
            Self::Name(both) => sized(to, b'n', both),
            Self::Bytes(bytes) => sized(to, b'b', bytes),
            Self::Again(number) => sized(to, b'a', &number.to_le_bytes()),
            Self::Other(op, argument) => {
                to.push(b'o');
                sized(to, *op, argument);
            }
        }
    }

    fn is_number(&self) -> bool {
        matches!(self, Self::Other(b'J' | b'K' | b'M', _))
    }

    fn is(&self, text: &[u8]) -> bool {
        match self {
            Self::Whole(one) => *one == text,
            Self::Text(parts) => matches!(&parts[..], [Part::Is(one)] if **one == *text),
            _ => false,
        }
    }
}

const MARK: u8 = b'(';
const STACK_GLOBAL: u8 = 0x93;
const MEMOIZE: u8 = 0x94;
const ADDITEMS: u8 = 0x90;
const FROZENSET: u8 = 0x91;

/// The argument of the operation at the start of `rest`, and what comes behind it.
fn argument(op: u8, rest: &[u8]) -> Option<(&[u8], &[u8])> {
    let sized = |width: usize| {
        let (size, rest) = rest.split_at_checked(width)?;
        let mut eight = [0; 8];
        eight[..width].copy_from_slice(size);
        rest.split_at_checked(usize::try_from(u64::from_le_bytes(eight)).ok()?)
    };
    match op {
        b'K' | b'h' | b'q' | 0x82 | 0x80 => rest.split_at_checked(1),
        b'M' | 0x83 => rest.split_at_checked(2),
        b'J' | b'j' | b'r' | 0x84 => rest.split_at_checked(4),
        b'G' | 0x95 => rest.split_at_checked(8),
        0x8a | b'U' | b'C' | 0x8c => sized(1),
        0x8b | b'T' | b'B' | b'X' => sized(4),
        0x8e | 0x96 | 0x8d => sized(8),
        // NEXT_BUFFER, READONLY_BUFFER, NONE, NEWTRUE, NEWFALSE, the empty ones, what builds, and STOP.
        0x97 | 0x98 | b'N' | 0x88 | 0x89 | b']' | b'a' | b'e' | b'l' | b')' | b't' | 0x85
        | 0x86 | 0x87 | b'}' | b'd' | b's' | b'u' | 0x8f | ADDITEMS | FROZENSET | b'0' | b'2'
        | MARK | b'1' | MEMOIZE | STACK_GLOBAL | b'R' | b'b' | b'o' | 0x81 | 0x92 | b'.' | b'Q' => {
            Some((&[], rest))
        }
        // The rest are of old protocols, whose arguments end with their line. Nothing here writes them.
        _ => None,
    }
}

fn number_of(argument: &[u8]) -> u64 {
    argument
        .iter()
        .rev()
        .fold(0, |number, byte| number << 8 | u64::from(*byte))
}

/// The entries of a pickle, before the members of its sets are put in order.
struct Found<'p> {
    entries: Vec<Entry<'p>>,
    /// For each [`Entry::Again`] number, the entry behind the object that the pickle numbered so.
    numbered_at: Vec<usize>,
    /// Whether a set or a frozenset of the pickle can have two members: only then can they have another order.
    has_order: bool,
}

fn entries<'p>(pickle: &'p [u8], mut leaves: Leaves) -> Result<Found<'p>, String> {
    // What the pickle numbered: one of which no reader can tell whether it is another object, or the order of the others.
    let mut numbered: Vec<Entry> = Vec::new();
    let mut numbered_at = Vec::new();
    // A member is one entry or more, and a set can get its members in several batches.
    let (mut has_order, mut has_batch) = (false, false);
    let (mut found, mut marks): (Vec<Entry>, Vec<usize>) =
        (Vec::with_capacity(pickle.len() / 4), Vec::new());
    let mut sizes: Vec<usize> = leaves.random.iter().map(String::len).collect();
    sizes.sort_unstable();
    sizes.dedup();
    let mut last: Option<Entry> = None;
    let mut rest = pickle;
    while let Some((op, behind)) = rest.split_first() {
        let op = *op;
        let (argument, behind) = argument(op, behind).ok_or_else(|| {
            format!(
                "operation {op:#x} at byte {} of a pickle is not known",
                pickle.len() - rest.len()
            )
        })?;
        rest = behind;
        match op {
            // The protocol, and the size of what comes.
            0x80 | 0x95 => continue,
            MEMOIZE => {
                numbered.push(last.clone().unwrap_or_else(|| {
                    numbered_at.push(found.len());
                    Entry::Again(numbered_at.len() as u64 - 1)
                }));
                continue;
            }
            b'h' | b'j' => {
                let one = usize::try_from(number_of(argument))
                    .ok()
                    .and_then(|number| numbered.get(number));
                let one = one
                    .ok_or("a pickle names an object that it did not number")?
                    .clone();
                last = (!matches!(one, Entry::Again(_))).then(|| one.clone());
                found.push(one);
                continue;
            }
            _ => last = None,
        }
        match op {
            MARK => marks.push(found.len()),
            b'e' | b'l' | b't' | b'd' | b'u' | ADDITEMS | FROZENSET | b'1' | b'o' => {
                let since = marks
                    .pop()
                    .ok_or("a pickle has no mark where it needs one")?
                    + 1;
                if matches!(op, ADDITEMS | FROZENSET) {
                    has_order |= found.len() > since + 1 || has_batch && op == ADDITEMS;
                    has_batch |= op == ADDITEMS;
                }
            }
            _ => {}
        }
        match op {
            STACK_GLOBAL => {
                let (Some(name), Some(module)) = (found.pop(), found.pop()) else {
                    return Err("a pickle has a name without its two texts".to_owned());
                };
                let mut both = Vec::new();
                module.write(&mut both);
                name.write(&mut both);
                last = Some(Entry::Name(Rc::new(both)));
            }
            0x8c | b'X' | 0x8d => last = Some(text(argument, &mut leaves, &sizes)?),
            b'C' | b'B' | 0x8e => last = Some(Entry::Bytes(argument)),
            _ => {
                found.push(Entry::Other(op, argument));
                continue;
            }
        }
        found.extend(last.clone());
    }
    Ok(Found {
        entries: found,
        numbered_at,
        has_order,
    })
}

/// `sizes` are those of the random names: of most texts the size alone says that they are none.
fn text<'p>(text: &'p [u8], leaves: &mut Leaves, sizes: &[usize]) -> Result<Entry<'p>, String> {
    if sizes.contains(&text.len())
        && std::str::from_utf8(text).is_ok_and(|text| leaves.random.contains(text))
    {
        return Ok(Entry::Text(Rc::new([])));
    }
    Ok(match without_address(text, leaves.is_named)? {
        // A place begins with a `/`.
        Cow::Borrowed(text) if !text.contains(&b'/') => Entry::Whole(text),
        text => Entry::Text(without_places(text, leaves.places).into()),
    })
}

/// The first `:` before a number, and the end of that number.
fn address(text: &[u8]) -> Option<(usize, usize)> {
    let mut from = 0;
    while let Some(at) = text[from..]
        .iter()
        .position(|byte| *byte == b':')
        .map(|at| at + from)
    {
        let digits = text[at + 1..]
            .iter()
            .take_while(|byte| byte.is_ascii_digit())
            .count();
        if digits > 0 {
            return Some((at, at + 1 + digits));
        }
        from = at + 1;
    }
    None
}

/// Pydantic names a type in its schema by module, name and address: `lib.Pair:94210[int:9311]`. Only a text that begins with a
/// name and the address of just that type is such a one. In any other a number after a colon is the user's.
fn without_address<'p>(text: &'p [u8], is_named: &mut IsNamed) -> Result<Cow<'p, [u8]>, String> {
    let of_type = address(text).and_then(|(at, end)| {
        let name = std::str::from_utf8(&text[..at])
            .ok()
            .filter(|name| !name.is_empty())?;
        Some((
            name,
            std::str::from_utf8(&text[at + 1..end])
                .ok()?
                .parse::<u64>()
                .ok()?,
        ))
    });
    match of_type {
        Some((name, number)) if is_named(name, number)? => {
            let (mut left, mut without) = (text, Vec::with_capacity(text.len()));
            while let Some((at, end)) = address(left) {
                without.extend_from_slice(&left[..at]);
                left = &left[end..];
            }
            without.extend_from_slice(left);
            Ok(Cow::Owned(without))
        }
        _ => Ok(Cow::Borrowed(text)),
    }
}

/// The text in parts, with the number of a place for its whole path, alone or before something below it, and not for a
/// directory beside it whose name begins the same.
fn without_places<'p>(text: Cow<'p, [u8]>, places: &[Vec<u8>]) -> Vec<Part<'p>> {
    let of_word = |byte: u8| {
        byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-') || byte >= 0x80
    };
    let starts = |at: usize| {
        let is_here = |place: &Vec<u8>| {
            text[at..]
                .strip_prefix(&place[..])
                .is_some_and(|rest| matches!(rest.first(), None | Some(b'/' | b':')))
        };
        if text[at] != b'/' || at > 0 && of_word(text[at - 1]) {
            return None;
        }
        let number = places
            .iter()
            .position(|place| !place.is_empty() && is_here(place))?;
        Some((u8::try_from(number).ok()?, at + places[number].len()))
    };
    let (mut parts, mut from, mut at) = (Vec::new(), 0, 0);
    while at < text.len() {
        match starts(at) {
            Some((number, end)) => {
                parts.push(Part::Is(Cow::Owned(text[from..at].to_vec())));
                parts.push(Part::Place(number));
                (from, at) = (end, end);
            }
            None => at += 1,
        }
    }
    if parts.is_empty() {
        return vec![Part::Is(text)];
    }
    parts.push(Part::Is(Cow::Owned(text[from..].to_vec())));
    parts
}

/// Which entries are places of code in the source files. A code object is written as its names, the number of its first line,
/// the table of its lines and columns, and the table of its handlers: a whole number and two byte strings in a row. A class
/// has the number of its first line by a name. Whatever else has one of these forms is taken for one too.
fn places_of_code(found: &[Entry]) -> Vec<bool> {
    let is_bytes = |at: usize| matches!(found.get(at), Some(Entry::Bytes(_)));
    let mut is_place = vec![false; found.len()];
    for at in 0..found.len() {
        if found[at].is_number() {
            let is_of_class = at > 0 && found[at - 1].is(b"__firstlineno__");
            if is_of_class {
                is_place[at] = true;
            } else if is_bytes(at + 1) && is_bytes(at + 2) {
                is_place[at..at + 2].fill(true);
            }
        }
    }
    is_place
}

/// The entries without the places of code in the source files, and these: nothing is in neither.
fn without_lines(found: &[Entry]) -> (Vec<u8>, Vec<u8>) {
    // Most entries are an operation without an argument, and are written as ten bytes.
    let (mut others, mut lines) = (Vec::with_capacity(12 * found.len()), Vec::new());
    for (entry, is_place) in found.iter().zip(places_of_code(found)) {
        if !is_place {
            entry.write(&mut others);
            continue;
        }
        entry.write(&mut lines);
        // One byte for the number and the table behind it
        if entry.is_number() {
            others.push(b'.');
        }
    }
    (others, lines)
}

/// Where no object, number or set is.
const NONE: u32 = u32::MAX;
/// A number that was not given anew yet.
const NOT_GIVEN: u64 = u64::MAX;
/// How many sets and copies of objects deep [`Order`] may go before the entries keep the order of the pickle.
const DEEPEST: usize = 4_000;

/// A digest of what an object is made of, by which the members of a set are put in order. It is the same in each process: that
/// of a set is of its members' in order, and a reference has that of the object that it names, whichever member holds that
/// object first. It says nothing of what the pickle gives an object after it made it, nor of which objects are one, so two
/// members can have the same one and yet differ ([`graph`]).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Key(u64, u64);

impl Key {
    fn of(kind: u8) -> Self {
        Self(0x243f_6a88_85a3_08d3, 0x1319_8a2e_0370_7344).with(u64::from(kind))
    }

    fn with(self, word: u64) -> Self {
        let fold = |a: u64, b: u64| {
            let product = u128::from(a) * u128::from(b);
            product as u64 ^ (product >> 64) as u64
        };
        Self(
            fold(self.0 ^ word, 0xa076_1d64_78bd_642f),
            fold(self.1 ^ word.rotate_left(32), 0xe703_7ed1_a0b4_28db) ^ self.0,
        )
    }

    fn and(self, other: Self) -> Self {
        self.with(other.0).with(other.1)
    }

    fn of_bytes(bytes: &[u8]) -> Self {
        bytes
            .chunks(8)
            .fold(Self::of(b'b').with(bytes.len() as u64), |key, chunk| {
                let mut eight = [0; 8];
                eight[..chunk.len()].copy_from_slice(chunk);
                key.with(u64::from_le_bytes(eight))
            })
    }
}

/// An object on the stack of the pickle's machine.
struct Object {
    /// Its first entry.
    start: usize,
    key: Key,
    /// The set whose members were added to it, or [`NONE`].
    set: u32,
    /// The last number that the pickle gave it, or [`NONE`]. The others follow in [`Shape::also`].
    numbers: u32,
}

/// The members of a set or a frozenset.
struct Set {
    /// Of each batch: its mark, the entry that adds its members, and how many it has.
    batches: Vec<(usize, usize, usize)>,
    /// Of each member: its first entry, the entry behind its last one, and its key.
    members: Vec<(usize, usize, Key)>,
    /// The entry behind the one that adds its last batch.
    end: usize,
    /// Whether something stands between two of its batches. Its members then keep the order of the pickle.
    apart: bool,
}

/// The objects of a pickle and its sets, as its entries make them on the stack of the pickle's machine.
struct Shape {
    stack: Vec<Object>,
    /// Of each mark: the height of the stack, and the mark's entry.
    marks: Vec<(usize, usize)>,
    /// Of each number: the first entry of its object and the entry behind its last one, or `usize::MAX` for both.
    spans: Vec<(usize, usize)>,
    keys: Vec<Key>,
    /// Of each number: the place of its object on the stack while it is there, or [`NONE`].
    place: Vec<u32>,
    /// Of each number: another one of the same object, or [`NONE`].
    also: Vec<u32>,
    sets: Vec<Set>,
    /// What the last operation took from the stack, as [`Set::members`].
    taken: Vec<(usize, usize, Key)>,
    /// Each reference to an object still on the stack, which may not have been whole yet: its entry and the number. That of a
    /// call which gives the object below what it holds is none of them.
    back: Vec<(usize, usize)>,
    /// What can be a call that gives the object below it on the stack what that one holds: the entry that begins each.
    giving: Vec<usize>,
    /// What is dropped beside these: what the pickle began of an object that holds itself, and has whole by then. The first
    /// entry of it, and the one that drops it.
    dropped: Vec<(usize, usize)>,
}

impl Shape {
    fn read(found: &[Entry], numbered_at: &[usize]) -> Self {
        let count = numbered_at.len();
        let mut shape = Self {
            stack: Vec::new(),
            marks: Vec::new(),
            spans: vec![(usize::MAX, usize::MAX); count],
            keys: vec![Key::of(b'?'); count],
            place: vec![NONE; count],
            also: vec![NONE; count],
            sets: Vec::new(),
            taken: Vec::new(),
            back: Vec::new(),
            giving: Vec::new(),
            dropped: Vec::new(),
        };
        let mut written = Vec::new();
        let mut next = 0;
        for (at, entry) in found.iter().enumerate() {
            match entry {
                Entry::Again(number) => {
                    let number = usize::try_from(*number).unwrap_or(usize::MAX);
                    match shape.place.get(number) {
                        // `setter(object, state)` begins with the object that lies below the setter
                        Some(&place) if place as usize + 2 == shape.stack.len() => {
                            shape.giving.push(at - 1);
                        }
                        Some(&place) if place != NONE => shape.back.push((at, number)),
                        _ => {}
                    }
                    shape.push(at, shape.key_of(number));
                }
                Entry::Other(op, _) if shape.operate(*op, at) => {}
                _ => {
                    written.clear();
                    entry.write(&mut written);
                    shape.push(at, Key::of_bytes(&written));
                }
            }
            while numbered_at
                .get(next)
                .is_some_and(|numbered| *numbered <= at + 1)
            {
                shape.number(next);
                next += 1;
            }
        }
        shape.take(0, found.len());
        shape
    }

    fn push(&mut self, start: usize, key: Key) {
        self.stack.push(Object {
            start,
            key,
            set: NONE,
            numbers: NONE,
        });
    }

    fn number(&mut self, number: usize) {
        let Some(place) = self.stack.len().checked_sub(1) else {
            return;
        };
        let top = &mut self.stack[place];
        self.also[number] = top.numbers;
        top.numbers = number as u32;
        self.place[number] = place as u32;
    }

    fn key(&self, object: &Object) -> Key {
        if object.set == NONE {
            return object.key;
        }
        let members = &self.sets[object.set as usize].members;
        let mut keys: Vec<Key> = members.iter().map(|member| member.2).collect();
        keys.sort_unstable();
        keys.iter()
            .fold(object.key.with(keys.len() as u64), |key, member| {
                key.and(*member)
            })
    }

    fn key_of(&self, number: usize) -> Key {
        match self.place.get(number) {
            Some(&place) if place != NONE => self.key(&self.stack[place as usize]),
            Some(_) => self.keys[number],
            None => Key::of(b'?'),
        }
    }

    /// Takes the objects from `from` on off the stack into [`Self::taken`]. The last one ends before `end`.
    fn take(&mut self, from: usize, end: usize) {
        self.taken.clear();
        for at in from.min(self.stack.len())..self.stack.len() {
            let object = &self.stack[at];
            let behind = self.stack.get(at + 1).map_or(end, |next| next.start);
            let key = self.key(object);
            let mut number = object.numbers;
            while number != NONE {
                let one = number as usize;
                self.spans[one] = (object.start, behind);
                self.keys[one] = key;
                self.place[one] = NONE;
                number = self.also[one];
            }
            self.taken.push((object.start, behind, key));
        }
        self.stack.truncate(from);
    }

    /// Does to the stack what the operation `op` at entry `at` does, unless it only adds an object of its own.
    fn operate(&mut self, op: u8, at: usize) -> bool {
        let top = self.stack.len();
        match op {
            MARK => self.marks.push((top, at)),
            0x85 | b'Q' => self.make(op, top.saturating_sub(1), None, at),
            0x86 | b'R' | 0x81 => self.make(op, top.saturating_sub(2), None, at),
            0x87 | 0x92 => self.make(op, top.saturating_sub(3), None, at),
            b't' | b'l' | b'd' | b'o' | FROZENSET => {
                let (height, mark) = self.marks.pop().unwrap_or((top, at));
                self.make(op, height, Some(mark), at);
                if op == FROZENSET {
                    self.sets.push(Set {
                        batches: vec![(mark, at, self.taken.len())],
                        members: self.taken.clone(),
                        end: at + 1,
                        apart: false,
                    });
                }
            }
            b'a' | b'b' => self.change(op, top.saturating_sub(1), at),
            b's' => self.change(op, top.saturating_sub(2), at),
            0x98 => self.change(op, top, at),
            b'e' | b'u' | ADDITEMS => {
                let (height, mark) = self.marks.pop().unwrap_or((top, at));
                self.change(op, height, at);
                if op == ADDITEMS {
                    self.add(mark, at);
                }
            }
            b'1' => {
                let (height, mark) = self.marks.pop().unwrap_or((top, at));
                self.take(height, at);
                self.dropped.push((mark, at));
            }
            b'0' if top > self.marks.last().map_or(0, |mark| mark.0) => {
                self.take(top - 1, at);
                let start = self.taken.first().map_or(at, |taken| taken.0);
                while self.giving.last().is_some_and(|giving| *giving > start) {
                    self.giving.pop();
                }
                if self.giving.pop_if(|giving| *giving == start).is_none() {
                    self.dropped.push((start, at));
                }
            }
            b'0' => {
                self.marks.pop();
            }
            b'2' => {
                let key = self
                    .stack
                    .last()
                    .map_or(Key::of(b'?'), |object| self.key(object));
                self.push(at, key);
            }
            b'.' => {
                self.take(0, at);
                self.marks.clear();
            }
            b'q' | b'r' => {}
            _ => return false,
        }
        true
    }

    /// Makes an object of those from `from` on, which begins at `mark` if it has one.
    fn make(&mut self, op: u8, from: usize, mark: Option<usize>, at: usize) {
        self.take(from, at);
        let start = mark
            .or(self.taken.first().map(|taken| taken.0))
            .unwrap_or(at);
        let key = Key::of(op).with(self.taken.len() as u64);
        let key = if op == FROZENSET {
            let mut members: Vec<Key> = self.taken.iter().map(|taken| taken.2).collect();
            members.sort_unstable();
            members.iter().fold(key, |key, member| key.and(*member))
        } else {
            self.taken.iter().fold(key, |key, taken| key.and(taken.2))
        };
        self.push(start, key);
    }

    /// Gives the object below those from `from` on what they are. The members of a set count in [`Self::key`].
    fn change(&mut self, op: u8, from: usize, at: usize) {
        self.take(from, at);
        if let Some(object) = self.stack.last_mut().filter(|_| op != ADDITEMS) {
            let key = object
                .key
                .with(0x100 | u64::from(op))
                .with(self.taken.len() as u64);
            object.key = self.taken.iter().fold(key, |key, taken| key.and(taken.2));
        }
    }

    /// Adds what the last operation took to the members of the set below.
    fn add(&mut self, mark: usize, at: usize) {
        let Some(object) = self.stack.last_mut() else {
            return;
        };
        if object.set == NONE {
            object.set = self.sets.len() as u32;
            self.sets.push(Set {
                batches: vec![(mark, at, self.taken.len())],
                members: self.taken.clone(),
                end: at + 1,
                apart: false,
            });
        } else {
            let set = &mut self.sets[object.set as usize];
            set.apart |= set.end != mark;
            set.batches.push((mark, at, self.taken.len()));
            set.members.extend_from_slice(&self.taken);
            set.end = at + 1;
        }
    }
}

/// Puts the members of each set in the order of their keys, and gives each number anew in the order in which its object now
/// comes: a member that comes first now holds each object that it shares with a later one. False where the keys do not tell
/// the order, and then all entries are as before: where two members of a set have one key and their order says something
/// ([`graph::any_order_serves`]), where an object of a set can hold another one or be held by it, as the pickle comes to the
/// one or the other first ([`graph::can_begin_elsewhere`]), and where an object would be written inside itself or the copies
/// go too deep.
fn put_in_order(found: &mut Found) -> bool {
    let mut shape = Shape::read(&found.entries, &found.numbered_at);
    if graph::can_begin_elsewhere(found, &shape) {
        return false;
    }
    let (mut moved, mut alike) = (false, false);
    for set in shape.sets.iter_mut().filter(|set| !set.apart) {
        if !set.members.is_sorted_by_key(|member| member.2) {
            set.members.sort_by_key(|member| member.2);
            moved = true;
        }
        alike |= set.members.windows(2).any(|two| two[0].2 == two[1].2);
    }
    if alike && !graph::any_order_serves(found, &shape) {
        return false;
    }
    if !moved {
        return true;
    }
    let Some(order) = Order::new(&found.entries, &found.numbered_at, &shape).written() else {
        return false;
    };
    found.entries = order
        .into_iter()
        .map(|one| match one {
            Out::At(at) => std::mem::replace(&mut found.entries[at], Entry::Again(NOT_GIVEN)),
            Out::Again(number) => Entry::Again(number),
        })
        .collect();
    true
}

/// One of the entries in order: an entry of the pickle, or a reference by a number given anew.
enum Out {
    At(usize),
    Again(u64),
}

/// The entries of a pickle in the order of [`put_in_order`], as they are written.
struct Order<'o> {
    found: &'o [Entry<'o>],
    numbered_at: &'o [usize],
    spans: &'o [(usize, usize)],
    sets: &'o [Set],
    /// Of each entry: the last number of an object that begins there, which is the outermost one, or [`NONE`].
    starting: Vec<u32>,
    /// Of each number: the next number of an object that begins at the same entry, or [`NONE`].
    inner: Vec<u32>,
    /// Of each entry: the first number that the pickle gave before it, or [`NONE`].
    first_numbered: Vec<u32>,
    /// Of each entry: the set whose first batch begins there, or [`NONE`].
    set_at: Vec<u32>,
    /// Of each number: the one that it is given anew, or [`NOT_GIVEN`].
    given: Vec<u64>,
    next: u64,
    /// Of each number: whether its object is being written.
    walking: Vec<bool>,
    /// The objects that are being written, with the entry behind each one.
    entered: Vec<(u32, usize)>,
    /// Of each entry: whether it was written.
    written: Vec<bool>,
    out: Vec<Out>,
    depth: usize,
}

impl<'o> Order<'o> {
    fn new(found: &'o [Entry<'o>], numbered_at: &'o [usize], shape: &'o Shape) -> Self {
        let count = numbered_at.len();
        let mut starting = vec![NONE; found.len() + 1];
        let mut inner = vec![NONE; count];
        for (number, (start, _)) in shape.spans.iter().enumerate() {
            if let Some(first) = starting.get_mut(*start) {
                inner[number] = *first;
                *first = number as u32;
            }
        }
        let mut first_numbered = vec![NONE; found.len() + 1];
        for (number, at) in numbered_at.iter().enumerate().rev() {
            if let Some(first) = first_numbered.get_mut(*at) {
                *first = number as u32;
            }
        }
        let mut set_at = vec![NONE; found.len() + 1];
        for (index, set) in shape.sets.iter().enumerate() {
            if let (false, Some((mark, ..))) = (set.apart, set.batches.first()) {
                set_at[*mark] = index as u32;
            }
        }
        Self {
            found,
            numbered_at,
            spans: &shape.spans,
            sets: &shape.sets,
            starting,
            inner,
            first_numbered,
            set_at,
            given: vec![NOT_GIVEN; count],
            next: 0,
            walking: vec![false; count],
            entered: Vec::new(),
            written: vec![false; found.len()],
            out: Vec::with_capacity(found.len()),
            depth: 0,
        }
    }

    /// All entries in order, or `None` where they can't be. Each entry of the pickle but a reference is written once.
    fn written(mut self) -> Option<Vec<Out>> {
        self.walk(0, self.found.len())?;
        let entries = self
            .found
            .iter()
            .filter(|entry| !matches!(entry, Entry::Again(_)));
        let written = self.out.iter().filter(|one| matches!(one, Out::At(_)));
        (written.count() == entries.count()).then_some(self.out)
    }

    /// Writes the entries from `from` to `to`: one object, or several in a row.
    fn walk(&mut self, from: usize, to: usize) -> Option<()> {
        self.depth += 1;
        if self.depth > DEEPEST {
            return None;
        }
        let (found, sets) = (self.found, self.sets);
        let base = self.entered.len();
        let mut at = from;
        while at < to {
            self.leave(base, at);
            if let Some((number, end)) = self.enter(at, to)? {
                self.out.push(Out::Again(number));
                at = end;
                continue;
            }
            if let Some(set) = sets.get(self.set_at[at] as usize) {
                let mut members = set.members.iter();
                for (mark, close, count) in &set.batches {
                    self.write(*mark)?;
                    for (start, end, _) in members.by_ref().take(*count) {
                        self.walk(*start, *end)?;
                    }
                    self.write(*close)?;
                }
                at = set.end;
            } else {
                match &found[at] {
                    Entry::Again(number) => self.again(usize::try_from(*number).ok()?)?,
                    _ => self.write(at)?,
                }
                at += 1;
            }
            self.give(at)?;
        }
        self.leave(base, usize::MAX);
        self.depth -= 1;
        Some(())
    }

    /// Ends the objects entered since `base` that end by `at`.
    fn leave(&mut self, base: usize, at: usize) {
        while let Some(&(number, end)) = self.entered[base..].last() {
            if end > at {
                break;
            }
            self.walking[number as usize] = false;
            self.entered.pop();
        }
    }

    /// The new number of an object that begins at `at` and was written before, and the entry behind it. Each other object
    /// that begins there and ends by `to` is entered. `None` where an object would be written inside itself.
    fn enter(&mut self, at: usize, to: usize) -> Option<Option<(u64, usize)>> {
        let mut number = self.starting[at];
        while number != NONE {
            let one = number as usize;
            let end = self.spans[one].1;
            if end <= to {
                if self.given[one] != NOT_GIVEN {
                    return Some(Some((self.given[one], end)));
                }
                if self.walking[one] {
                    return None;
                }
                self.walking[one] = true;
                self.entered.push((number, end));
            }
            number = self.inner[one];
        }
        Some(None)
    }

    /// Writes a reference: by the new number of its object where that was written before, else the object itself.
    fn again(&mut self, number: usize) -> Option<()> {
        let given = *self.given.get(number)?;
        if given != NOT_GIVEN {
            self.out.push(Out::Again(given));
            return Some(());
        }
        let (start, end) = self.spans[number];
        if self.walking[number] || start == usize::MAX {
            return None;
        }
        self.walk(start, end)?;
        (self.given[number] != NOT_GIVEN).then_some(())
    }

    fn write(&mut self, at: usize) -> Option<()> {
        if std::mem::replace(&mut self.written[at], true) {
            return None;
        }
        self.out.push(Out::At(at));
        Some(())
    }

    /// Gives the next numbers to the objects that the pickle numbered before entry `at`.
    fn give(&mut self, at: usize) -> Option<()> {
        let mut number = self.first_numbered[at] as usize;
        while self.numbered_at.get(number) == Some(&at) {
            if self.given[number] != NOT_GIVEN {
                return None;
            }
            self.given[number] = self.next;
            self.next += 1;
            number += 1;
        }
        Some(())
    }
}
