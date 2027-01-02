//! What a pickle holds where the order of its sets cannot be told from their members' keys.
//!
//! Two members can have one key and yet differ in what holds them, in which of their objects are one, or in what the pickle
//! gives them only after it made them, as the closure of a function or the attributes of a class. Here the pickle is read as
//! the graph of its objects, and each object gets a color from all that it holds and all that holds it. The members of a set
//! come in the order of their colors. Of those that still have one color, any can come first, but what they share with
//! others then has to come in the same order everywhere: so they get colors of their own, and the colors are made again.

use super::{ADDITEMS, Entry, FROZENSET, Found, Key, MARK, Shape};
use std::collections::{HashMap, HashSet};
use std::ops::Range;

/// The place of each member of a set in it.
const ANYWHERE: u32 = u32::MAX;

/// One object holds another one.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Hold {
    /// The operation that put it there, and the place among all that this one holds, or [`ANYWHERE`].
    at: (u8, u32),
    /// The other one of the two: who is held in [`Graph::holds`], who holds it in [`Graph::held_by`].
    other: u32,
}

struct Graph<'e> {
    /// Of each object: the entry that begins it.
    entries: Vec<&'e Entry<'e>>,
    /// Of each object: whether its entry is a place of code in a source file.
    is_place: Vec<bool>,
    holds: Vec<Vec<Hold>>,
    held_by: Vec<Vec<Hold>>,
    /// Of each object: the entry at which it was made, and of each number: its object.
    made_at: Vec<usize>,
    numbered: Vec<u32>,
    root: u32,
}

/// Whether the objects of a set can come in another way than that of its members' order alone. Objects that hold each other
/// are one after another inside the one to which the pickle comes first. Where that one can be another one of them, since a
/// member or something else inside the set holds it too, a key says which one came first. So it is where the pickle began a
/// tuple or a frozenset that holds itself, and dropped what it began: inside a set, around one, or of a set itself.
pub(super) fn can_begin_elsewhere(found: &Found, shape: &Shape) -> bool {
    let is_frozenset = |entry: Option<&Entry>| match entry {
        Some(Entry::Again(number)) => usize::try_from(*number)
            .ok()
            .and_then(|number| {
                found
                    .entries
                    .get(found.numbered_at.get(number)?.checked_sub(1)?)
            })
            .is_some_and(|made| matches!(made, Entry::Other(FROZENSET, _))),
        _ => false,
    };
    if shape
        .dropped
        .iter()
        .any(|(_, at)| is_frozenset(found.entries.get(at + 1)))
    {
        return true;
    }
    let mut graph = None;
    shape
        .sets
        .iter()
        .filter(|set| !set.apart && set.members.len() > 1)
        .any(|set| {
            let from = set.batches[0].0;
            // What is dropped lies inside the set, or the set inside what is dropped
            if shape.dropped[shape.dropped.partition_point(|(_, at)| *at < from)..]
                .iter()
                .any(|(begun, at)| *at < set.end || *begun <= from)
            {
                return true;
            }
            let backs = &shape.back[shape.back.partition_point(|back| back.0 < from)
                ..shape.back.partition_point(|back| back.0 < set.end)];
            let mut inside = backs
                .iter()
                .filter(|back| shape.spans[back.1].0 > from)
                .peekable();
            if inside.peek().is_none() {
                return false;
            }
            let graph =
                graph.get_or_insert_with(|| Graph::read(&found.entries, &found.numbered_at, &[]));
            graph.as_ref().is_some_and(|graph| {
                let its = graph.made_at.partition_point(|at| *at <= from) as u32
                    ..graph.made_at.partition_point(|at| *at < set.end) as u32;
                graph.has_two_ways_in(&its, inside.map(|back| graph.numbered[back.1]))
            })
        })
}

/// Whether any order of the members that have one key gives the same bytes: each of them can take the place of the others with
/// all that it holds, and is in no other set, which would have them in an order of its own. The entries then stay as they are,
/// and with them the digest under which results are kept.
pub(super) fn any_order_serves(found: &Found, shape: &Shape) -> bool {
    let Some(graph) = Graph::read(&found.entries, &found.numbered_at, &[]) else {
        return false;
    };
    let colors = graph.colors();
    let is_member = |held: &&Hold| held.at.1 == ANYWHERE;
    // How many members the keys tell apart in all sets, and how many the colors do, which know more of each
    let (mut by_keys, mut by_colors) = (0, 0);
    for set in &shape.sets {
        by_keys += HashSet::<Key>::from_iter(set.members.iter().map(|member| member.2)).len();
    }
    for holds in &graph.holds {
        let mut alike = HashMap::<Key, Vec<u32>>::new();
        for held in holds.iter().filter(is_member) {
            let color = colors[held.other as usize];
            alike.entry(color).or_default().push(held.other);
        }
        by_colors += alike.len();
        let mut several = alike.values().filter(|all| all.len() > 1).flatten();
        if several.any(|one| {
            graph.held_by[*one as usize]
                .iter()
                .filter(is_member)
                .count()
                > 1
        }) {
            return false;
        }
    }
    let is_apart = shape.sets.iter().any(|set| set.apart);
    !is_apart && by_keys == by_colors && graph.to_tell_apart(&colors).is_none()
}

/// The bytes of [`super::contents`]' two digests, each the same for equal contents.
pub(super) fn written(
    found: &[Entry],
    numbered_at: &[usize],
    is_place: &[bool],
) -> Option<(Vec<u8>, Vec<u8>)> {
    let graph = Graph::read(found, numbered_at, is_place)?;
    let mut colors = graph.colors();
    let lines = graph.places(&colors);
    while let Some(alike) = graph.to_tell_apart(&colors) {
        for (place, one) in alike.into_iter().enumerate() {
            colors[one as usize] = colors[one as usize].and(Key::of(b'1')).with(place as u64);
        }
        graph.refine(&mut colors);
    }
    Some((graph.contents(&colors), lines))
}

impl<'e> Graph<'e> {
    /// `None` for a pickle that takes from its stack what is not there.
    fn read(found: &'e [Entry<'e>], numbered_at: &[usize], is_place: &[bool]) -> Option<Self> {
        let mut graph = Self {
            entries: Vec::new(),
            is_place: Vec::new(),
            holds: Vec::new(),
            held_by: Vec::new(),
            made_at: Vec::new(),
            numbered: Vec::new(),
            root: 0,
        };
        let (mut stack, mut marks) = (Vec::new(), Vec::new());
        for (at, entry) in found.iter().enumerate() {
            let op = match entry {
                Entry::Again(number) => {
                    stack.push(*graph.numbered.get(usize::try_from(*number).ok()?)?);
                    b'h'
                }
                Entry::Other(op, _) => *op,
                _ => 0,
            };
            // How many objects it takes from the stack
            let takes = match op {
                b'0' if marks.last() == Some(&stack.len()) => {
                    marks.pop();
                    0
                }
                0x85 | b'Q' | b'a' | b'b' | b'0' => 1,
                0x86 | b'R' | 0x81 | b's' => 2,
                0x87 | 0x92 => 3,
                b't' | b'l' | b'd' | b'o' | FROZENSET | b'e' | b'u' | ADDITEMS | b'1' => {
                    stack.len().checked_sub(marks.pop()?)?
                }
                _ => 0,
            };
            let taken = stack.split_off(stack.len().checked_sub(takes)?);
            match op {
                MARK => marks.push(stack.len()),
                b'h' | b'q' | b'r' | 0x98 | b'1' => {}
                b'2' => stack.push(*stack.last()?),
                b'.' => graph.root = *stack.last()?,
                b'a' | b'b' | b's' | b'e' | b'u' | ADDITEMS => {
                    graph.hold(*stack.last()?, op, &taken)
                }
                b'0' => {
                    if let (Some(one), Some(call)) = (stack.last(), taken.first())
                        && graph.gives(*call, *one)
                    {
                        graph.hold(*one, op, &taken);
                    }
                }
                _ => {
                    let made = u32::try_from(graph.entries.len()).ok()?;
                    graph.entries.push(entry);
                    graph
                        .is_place
                        .push(is_place.get(at).copied().unwrap_or(false));
                    graph.made_at.push(at);
                    graph.holds.push(Vec::new());
                    graph.held_by.push(Vec::new());
                    graph.hold(made, op, &taken);
                    stack.push(made);
                }
            }
            while numbered_at
                .get(graph.numbered.len())
                .is_some_and(|numbered| *numbered <= at + 1)
            {
                graph.numbered.push(*stack.last()?);
            }
        }
        Some(graph)
    }

    fn hold(&mut self, one: u32, op: u8, taken: &[u32]) {
        for held in taken {
            let place = match op {
                ADDITEMS | FROZENSET => ANYWHERE,
                _ => self.holds[one as usize].len() as u32,
            };
            self.holds[one as usize].push(Hold {
                at: (op, place),
                other: *held,
            });
            self.held_by[*held as usize].push(Hold {
                at: (op, place),
                other: one,
            });
        }
    }

    /// Whether `call` is one of `setter(one, state)`, whose result the pickle drops: `one` then has that state.
    fn gives(&self, call: u32, one: u32) -> bool {
        matches!(self.entries[call as usize], Entry::Other(b'R', _))
            && self.holds[call as usize]
                .get(1)
                .and_then(|arguments| self.holds[arguments.other as usize].first())
                .is_some_and(|first| first.other == one)
    }

    /// Whether some of the objects `its`, those of one set, hold each other, and two of them are held by others of the set too.
    /// `backs` has one at least of all that hold each other.
    fn has_two_ways_in(&self, its: &Range<u32>, backs: impl Iterator<Item = u32>) -> bool {
        let mut seen = HashSet::new();
        for back in backs {
            if seen.contains(&back) {
                continue;
            }
            let reached =
                |all: &[Vec<Hold>], among: Option<&HashSet<u32>>| {
                    let (mut reached, mut left) = (HashSet::from([back]), vec![back]);
                    while let Some(one) = left.pop() {
                        left.extend(all[one as usize].iter().map(|held| held.other).filter(
                            |other| {
                                its.contains(other)
                                    && among.is_none_or(|among| among.contains(other))
                                    && reached.insert(*other)
                            },
                        ));
                    }
                    reached
                };
            let each_other = reached(&self.held_by, Some(&reached(&self.holds, None)));
            let ways = each_other.iter().filter(|one| {
                self.held_by[**one as usize].iter().any(|by| {
                    !each_other.contains(&by.other)
                        && (its.contains(&by.other)
                            || by.at.0 == ADDITEMS && by.other + 1 == its.start)
                })
            });
            if ways.count() > 1 {
                return true;
            }
            seen.extend(each_other);
        }
        false
    }

    /// What the object is without all that it holds.
    fn own(&self, one: usize) -> Vec<u8> {
        let mut own = Vec::new();
        if self.is_place[one] {
            own.push(b'.');
        } else {
            self.entries[one].write(&mut own);
        }
        own
    }

    /// Of each object: a color that another one has only where nothing that it holds or that holds it tells the two apart.
    fn colors(&self) -> Vec<Key> {
        let mut colors = (0..self.entries.len())
            .map(|one| Key::of_bytes(&self.own(one)))
            .collect();
        self.refine(&mut colors);
        colors
    }

    /// Gives two objects other colors where what they hold or what holds them has other ones, until none is told from another.
    fn refine(&self, colors: &mut Vec<Key>) {
        let count = |colors: &[Key]| {
            let mut sorted = colors.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            sorted.len()
        };
        let mut told = count(colors);
        loop {
            let of = |all: &[Hold]| {
                let mut all: Vec<_> = all
                    .iter()
                    .map(|one| (one.at, colors[one.other as usize]))
                    .collect();
                all.sort_unstable();
                all.iter().fold(
                    Key::of(b'(').with(all.len() as u64),
                    |key, ((op, place), color)| {
                        key.with(u64::from(*op) << 32 | u64::from(*place))
                            .and(*color)
                    },
                )
            };
            *colors = (0..colors.len())
                .map(|one| {
                    colors[one]
                        .and(of(&self.holds[one]))
                        .and(of(&self.held_by[one]))
                })
                .collect();
            let now = count(colors);
            if now == told {
                return;
            }
            told = now;
        }
    }

    /// What `one` holds, in an order that only its members of one color owe to the pickle. That order is the same in each set.
    fn in_order(&self, one: u32, colors: &[Key]) -> Vec<Hold> {
        let mut all = self.holds[one as usize].clone();
        all.sort_by_key(|held| (held.at.1, colors[held.other as usize], held.other));
        all
    }

    /// Members of one set that have one color, of the least color where their order says something: all of them where each
    /// can change places with the first one, else the first one alone. Of the others any order gives the same bytes.
    fn to_tell_apart(&self, colors: &[Key]) -> Option<Vec<u32>> {
        let color = |held: &Hold| colors[held.other as usize];
        let runs = (0..self.holds.len() as u32).filter_map(|one| {
            if !self.holds[one as usize]
                .iter()
                .any(|held| held.at.1 == ANYWHERE)
            {
                return None;
            }
            let mut all = self.in_order(one, colors);
            all.retain(|held| held.at.1 == ANYWHERE);
            let mut runs = all
                .chunk_by(|one, next| color(one) == color(next))
                .filter_map(|alike| {
                    let first = alike[0].other;
                    let (mut all_can, mut alone) = (true, true);
                    for other in &alike[1..] {
                        match self.can_change_places(first, other.other, colors) {
                            Some(moves_no_other) => alone &= moves_no_other,
                            None => all_can = false,
                        }
                    }
                    let count = if all_can { alike.len() } else { 1 };
                    (!all_can || !alone).then(|| {
                        alike[..count]
                            .iter()
                            .map(|held| held.other)
                            .collect::<Vec<u32>>()
                    })
                });
            runs.next()
        });
        runs.min_by_key(|run| (colors[run[0] as usize], run[0]))
    }

    /// Whether the graph is the same with `one` and `other` in each other's place, and with them what only they hold or are
    /// held by: None where it is not, else whether these two are the only members of a set that then have another place in it.
    fn can_change_places(&self, one: u32, other: u32, colors: &[Key]) -> Option<bool> {
        let of_set = (one, other);
        let mut with = HashMap::from([(one, other), (other, one)]);
        let (mut left, mut stay) = (vec![(one, other)], HashSet::new());
        while let Some((one, other)) = left.pop() {
            if colors[one as usize] != colors[other as usize] {
                return None;
            }
            for all in [&self.holds, &self.held_by] {
                let (mut ones, mut others) =
                    (all[one as usize].clone(), all[other as usize].clone());
                ones.sort_unstable();
                others.sort_unstable();
                let both: Vec<Hold> = ones
                    .iter()
                    .filter(|held| others.binary_search(held).is_ok())
                    .copied()
                    .collect();
                stay.extend(both.iter().map(|held| held.other));
                ones.retain(|held| both.binary_search(held).is_err());
                others.retain(|held| both.binary_search(held).is_err());
                if ones.len() != others.len() {
                    return None;
                }
                let order = |held: &Hold| (held.at, colors[held.other as usize], held.other);
                ones.sort_by_key(order);
                others.sort_by_key(order);
                for (one, other) in ones.iter().zip(&others) {
                    if one.at != other.at {
                        return None;
                    }
                    match (with.get(&one.other), with.get(&other.other)) {
                        (Some(its), _) if *its == other.other => {}
                        (None, None) => {
                            with.insert(one.other, other.other);
                            with.insert(other.other, one.other);
                            left.push((one.other, other.other));
                        }
                        _ => return None,
                    }
                }
            }
        }
        if stay.iter().any(|one| with.contains_key(one)) {
            return None;
        }
        // A set that moves with all its members keeps their order
        Some(
            with.keys()
                .filter(|moved| **moved != of_set.0 && **moved != of_set.1)
                .all(|moved| {
                    let mut holders = self.held_by[*moved as usize].iter();
                    holders.all(|by| by.at.1 != ANYWHERE || with.contains_key(&by.other))
                }),
        )
    }

    /// The places of the code in the source files, each with the color of the object that it is.
    fn places(&self, colors: &[Key]) -> Vec<u8> {
        let mut places: Vec<(Key, Vec<u8>)> = (0..self.entries.len())
            .filter(|one| self.is_place[*one])
            .map(|one| {
                let mut place = Vec::new();
                self.entries[one].write(&mut place);
                (colors[one], place)
            })
            .collect();
        places.sort();
        places.into_iter().flat_map(|(_, place)| place).collect()
    }

    /// Each object from the last one of the pickle on, with what it holds, or its number where it was written before.
    fn contents(&self, colors: &[Key]) -> Vec<u8> {
        // No list of entries begins with this byte
        let mut to = vec![b'g'];
        let mut numbers = HashMap::new();
        let mut left = vec![self.root];
        while let Some(one) = left.pop() {
            if let Some(number) = numbers.get(&one) {
                to.push(b'a');
                to.extend_from_slice(&u64::to_le_bytes(*number));
                continue;
            }
            numbers.insert(one, numbers.len() as u64);
            to.extend(self.own(one as usize));
            let all = self.in_order(one, colors);
            to.extend_from_slice(&(all.len() as u64).to_le_bytes());
            to.extend(all.iter().map(|held| held.at.0));
            left.extend(all.iter().rev().map(|held| held.other));
        }
        to
    }
}
