use std::cmp::Ordering;
use std::collections::HashMap;

// ========================= Core types =========================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LKind {
    S = 0,
    P = 1,
    D = 2,
    F = 3,
}

/// Convert (Lx, Ly, Lz) to angular momentum kind.
#[inline(always)]
pub fn lkind_from_lquant(lq: [isize; 3]) -> LKind {
    match (lq[0] + lq[1] + lq[2]) {
        0 => LKind::S,
        1 => LKind::P,
        2 => LKind::D,
        _ => LKind::F, // extend if you ever need higher
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct AOKey {
    pub element: String,
    pub n: u8, // principal n from your basis file
    pub l: LKind,
}
impl AOKey {
    #[inline(always)]
    pub fn simple(element: &str, n: u8, l: LKind) -> Self {
        AOKey {
            element: element.to_string(),
            n,
            l,
        }
    }
}

/// Symmetric key so κ_ij == κ_ji automatically.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct KappaKey(pub AOKey, pub AOKey);
impl KappaKey {
    #[inline(always)]
    pub fn new(a: AOKey, b: AOKey) -> Self {
        let left = (a.element.as_str(), a.n, a.l as u8);
        let right = (b.element.as_str(), b.n, b.l as u8);
        if left <= right {
            KappaKey(a, b)
        } else {
            KappaKey(b, a)
        }
    }
}

// ========================= Parameter store =========================

#[derive(Debug, Default, Clone)]
pub struct EHParams {
    // Ionization potentials (use eV or hartree consistently)
    pub ip_nl_elem: HashMap<AOKey, f64>, // exact (element,n,l)
    pub ip_elem_l: HashMap<(String, LKind), f64>, // (element,l)
    pub ip_l: HashMap<LKind, f64>,       // l-only
    pub ip_global: Option<f64>,          // last-resort

    // Kappa (Wolfsberg–Helmholtz factor)
    pub kappa_exact: HashMap<KappaKey, f64>, // exact AO pair
    pub kappa_elem_l: HashMap<((String, LKind), (String, LKind)), f64>, // (elem,l)x(elem,l)
    pub kappa_l: HashMap<(LKind, LKind), f64>, // (l_i,l_j)
    pub kappa_global: Option<f64>,           // last-resort
}

impl EHParams {
    pub fn new() -> Self {
        Self::default()
    }

    // --------- Queries with fallbacks ---------
    #[inline(always)]
    pub fn ip_for(&self, key: &AOKey) -> Option<f64> {
        self.ip_nl_elem
            .get(key)
            .copied()
            .or_else(|| self.ip_elem_l.get(&(key.element.clone(), key.l)).copied())
            .or_else(|| self.ip_l.get(&key.l).copied())
            .or(self.ip_global)
    }

    #[inline(always)]
    pub fn kappa_for(&self, ai: &AOKey, aj: &AOKey) -> Option<f64> {
        if let Some(v) = self.kappa_exact.get(&KappaKey::new(ai.clone(), aj.clone())) {
            return Some(*v);
        }
        let eili = (ai.element.clone(), ai.l);
        let eilj = (aj.element.clone(), aj.l);
        if let Some(v) = self.kappa_elem_l.get(&(eili.clone(), eilj.clone())) {
            return Some(*v);
        }
        if let Some(v) = self.kappa_elem_l.get(&(eilj, eili)) {
            return Some(*v);
        }
        if let Some(v) = self.kappa_l.get(&(ai.l, aj.l)) {
            return Some(*v);
        }
        if let Some(v) = self.kappa_l.get(&(aj.l, ai.l)) {
            return Some(*v);
        }
        self.kappa_global
    }

    // --------- Setters: IPs ---------
    #[inline(always)]
    pub fn set_ip_global(&mut self, val: f64) -> &mut Self {
        self.ip_global = Some(val);
        self
    }
    #[inline(always)]
    pub fn set_ip_l(&mut self, l: LKind, val: f64) -> &mut Self {
        self.ip_l.insert(l, val);
        self
    }
    #[inline(always)]
    pub fn set_ip_elem_l<S: Into<String>>(&mut self, e: S, l: LKind, val: f64) -> &mut Self {
        self.ip_elem_l.insert((e.into(), l), val);
        self
    }
    #[inline(always)]
    pub fn set_ip_nl_elem<S: Into<String>>(
        &mut self,
        e: S,
        n: u8,
        l: LKind,
        val: f64,
    ) -> &mut Self {
        self.ip_nl_elem.insert(AOKey::simple(&e.into(), n, l), val);
        self
    }

    // --------- Setters: κ ---------
    #[inline(always)]
    pub fn set_kappa_global(&mut self, val: f64) -> &mut Self {
        self.kappa_global = Some(val);
        self
    }
    #[inline(always)]
    pub fn set_kappa_l(&mut self, l1: LKind, l2: LKind, val: f64) -> &mut Self {
        self.kappa_l.insert((l1, l2), val);
        self
    }
    #[inline(always)]
    pub fn set_kappa_elem_l<S: Into<String>>(
        &mut self,
        e1: S,
        l1: LKind,
        e2: S,
        l2: LKind,
        val: f64,
    ) -> &mut Self {
        self.kappa_elem_l
            .insert(((e1.into(), l1), (e2.into(), l2)), val);
        self
    }
    #[inline(always)]
    pub fn set_kappa_exact(&mut self, a: AOKey, b: AOKey, val: f64) -> &mut Self {
        self.kappa_exact.insert(KappaKey::new(a, b), val);
        self
    }

    // --------- Fluent helpers ---------
    #[inline(always)]
    pub fn with_ip_global(mut self, v: f64) -> Self {
        self.set_ip_global(v);
        self
    }
    #[inline(always)]
    pub fn with_kappa_global(mut self, v: f64) -> Self {
        self.set_kappa_global(v);
        self
    }

    // ======== Runtime updates for optimization ========

    /// Update or insert an exact IP for (element, n, l).
    #[inline(always)]
    pub fn update_ip_nl(&mut self, element: &str, n: u8, l: LKind, value: f64) {
        self.set_ip_nl_elem(element, n, l, value);
    }

    /// Update or insert an element+ℓ IP fallback (overrides ℓ-only/global for that element).
    #[inline(always)]
    pub fn update_ip_elem_l(&mut self, element: &str, l: LKind, value: f64) {
        self.set_ip_elem_l(element, l, value);
    }

    /// Update an ℓ-only fallback IP.
    #[inline(always)]
    pub fn update_ip_l(&mut self, l: LKind, value: f64) {
        self.set_ip_l(l, value);
    }

    /// Adjust an exact IP by delta (additive). Creates if missing.
    #[inline(always)]
    pub fn adjust_ip_nl(&mut self, element: &str, n: u8, l: LKind, delta: f64) {
        let key = AOKey::simple(element, n, l);
        let newv = self.ip_nl_elem.get(&key).copied().unwrap_or(0.0) + delta;
        self.ip_nl_elem.insert(key, newv);
    }

    /// Update or insert an exact κ for ((element_i,n_i,ℓ_i),(element_j,n_j,ℓ_j)) (symmetric).
    #[inline(always)]
    pub fn update_kappa_exact(&mut self, ai: AOKey, aj: AOKey, value: f64) {
        self.set_kappa_exact(ai, aj, value);
    }

    /// Update κ for (ℓ_i, ℓ_j) fallback.
    #[inline(always)]
    pub fn update_kappa_l(&mut self, li: LKind, lj: LKind, value: f64) {
        self.set_kappa_l(li, lj, value);
    }

    /// Update κ for (element_i,ℓ_i) × (element_j,ℓ_j) (higher priority fallback).
    #[inline(always)]
    pub fn update_kappa_elem_l(&mut self, ei: &str, li: LKind, ej: &str, lj: LKind, value: f64) {
        self.set_kappa_elem_l(ei, li, ej, lj, value);
    }

    /// Adjust κ_l pair by delta (additive). Creates if missing.
    #[inline(always)]
    pub fn adjust_kappa_l(&mut self, li: LKind, lj: LKind, delta: f64) {
        let key = (li, lj);
        let newv = self.kappa_l.get(&key).copied().unwrap_or(0.0) + delta;
        self.kappa_l.insert(key, newv);
    }

    /// Adjust κ_exact by delta (additive). Creates if missing.
    #[inline(always)]
    pub fn adjust_kappa_exact(&mut self, ai: AOKey, aj: AOKey, delta: f64) {
        let k = KappaKey::new(ai, aj);
        let newv = self.kappa_exact.get(&k).copied().unwrap_or(0.0) + delta;
        self.kappa_exact.insert(k, newv);
    }

    /// Batch update: apply a closure that mutates the params; useful for “try a step” patterns.
    #[inline(always)]
    pub fn apply_updates<F>(&mut self, f: F)
    where
        F: FnOnce(&mut EHParams),
    {
        f(self);
    }

    /// Snapshot current parameters (cheap clone of hashmaps).
    #[inline(always)]
    pub fn snapshot(&self) -> EHParams {
        self.clone()
    }

    /// Restore from a previous snapshot.
    #[inline(always)]
    pub fn restore(&mut self, snap: EHParams) {
        *self = snap;
    }
}

// ========================= TOML loader =========================

use serde::Deserialize;
use std::fs;

#[derive(Deserialize)]
struct ParamsToml {
    // simple scalars
    ip_global: Option<f64>,
    kappa_global: Option<f64>,

    // maps
    ip_l: Option<std::collections::HashMap<String, f64>>,
    ip_elem_l: Option<std::collections::HashMap<String, std::collections::HashMap<String, f64>>>,

    // arrays of tables
    ip_nl_elem: Option<Vec<IpNlElem>>,
    kappa_exact: Option<Vec<KappaExactEntry>>,

    // maps with composite string keys
    kappa_l: Option<std::collections::HashMap<String, f64>>,
    kappa_elem_l: Option<std::collections::HashMap<String, std::collections::HashMap<String, f64>>>,
}

#[derive(Deserialize)]
struct IpNlElem {
    element: String,
    n: u8,
    l: String,
    value: f64,
}

#[derive(Deserialize)]
struct KappaEnd {
    element: String,
    n: u8,
    l: String,
}

#[derive(Deserialize)]
struct KappaExactEntry {
    a: KappaEnd,
    b: KappaEnd,
    value: f64,
}

#[inline(always)]
fn parse_lkind_str(s: &str) -> LKind {
    match s.trim().to_ascii_uppercase().as_str() {
        "S" => LKind::S,
        "P" => LKind::P,
        "D" => LKind::D,
        "F" => LKind::F,
        other => panic!("Unknown angular label for ℓ: '{other}' (expected S/P/D/F)"),
    }
}

impl EHParams {
    /// Load parameters from a TOML string.
    pub fn from_toml_str(input: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let parsed: ParamsToml = toml::from_str(input)?;

        let mut out = EHParams::new();
        out.ip_global = parsed.ip_global;
        out.kappa_global = parsed.kappa_global;

        // ip_l: { "S": 15.0, "P": 11.0, ... }
        if let Some(map) = parsed.ip_l {
            for (lk, v) in map {
                out.set_ip_l(parse_lkind_str(&lk), v);
            }
        }

        // ip_elem_l: { "C": {"S": 21.4, "P": 11.3}, "O": {...}, ... }
        if let Some(elem_map) = parsed.ip_elem_l {
            for (elem, inner) in elem_map {
                for (lk, v) in inner {
                    out.set_ip_elem_l(elem.as_str(), parse_lkind_str(&lk), v);
                }
            }
        }

        // ip_nl_elem: [ {element="C", n=2, l="P", value=..}, ... ]
        if let Some(v) = parsed.ip_nl_elem {
            for e in v {
                out.set_ip_nl_elem(e.element.as_str(), e.n, parse_lkind_str(&e.l), e.value);
            }
        }

        // kappa_l: { "S,S": 1.75, "S,P": 1.80, ... }
        if let Some(map) = parsed.kappa_l {
            for (pair, val) in map {
                let mut parts = pair.split(',').map(|x| x.trim());
                let a = parts.next().unwrap_or_default();
                let b = parts.next().unwrap_or_default();
                if a.is_empty() || b.is_empty() {
                    return Err(format!("Bad kappa_l key '{}'; expected like 'S,P'", pair).into());
                }
                out.set_kappa_l(parse_lkind_str(a), parse_lkind_str(b), val);
            }
        }

        // kappa_elem_l: { "C,S": {"H,S": 1.85, ...}, ... }
        if let Some(outer) = parsed.kappa_elem_l {
            for (lhs, inner) in outer {
                let mut parts_lhs = lhs.split(',').map(|x| x.trim());
                let el1 = parts_lhs.next().unwrap_or_default();
                let l1s = parts_lhs.next().unwrap_or_default();
                if el1.is_empty() || l1s.is_empty() {
                    return Err(
                        format!("Bad kappa_elem_l LHS '{}'; expected like 'C,S'", lhs).into(),
                    );
                }
                let l1 = parse_lkind_str(l1s);

                for (rhs, val) in inner {
                    let mut parts_rhs = rhs.split(',').map(|x| x.trim());
                    let el2 = parts_rhs.next().unwrap_or_default();
                    let l2s = parts_rhs.next().unwrap_or_default();
                    if el2.is_empty() || l2s.is_empty() {
                        return Err(
                            format!("Bad kappa_elem_l RHS '{}'; expected like 'H,S'", rhs).into(),
                        );
                    }
                    let l2 = parse_lkind_str(l2s);

                    out.set_kappa_elem_l(el1, l1, el2, l2, val);
                }
            }
        }

        // kappa_exact: [ {a={...}, b={...}, value=...}, ... ]
        if let Some(entries) = parsed.kappa_exact {
            for e in entries {
                let a = AOKey::simple(&e.a.element, e.a.n, parse_lkind_str(&e.a.l));
                let b = AOKey::simple(&e.b.element, e.b.n, parse_lkind_str(&e.b.l));
                out.set_kappa_exact(a, b, e.value);
            }
        }

        Ok(out)
    }

    /// Load parameters from a TOML file path.
    pub fn from_toml_file(path: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let s = fs::read_to_string(path)?;
        Self::from_toml_str(&s)
    }

    /// Serialize the current parameters to a TOML string.
    pub fn to_toml_string(&self) -> Result<String, Box<dyn std::error::Error>> {
        use serde::Serialize;
        use std::collections::BTreeMap;

        #[derive(Serialize)]
        struct ParamsTomlOut {
            ip_global: Option<f64>,
            kappa_global: Option<f64>,
            ip_l: BTreeMap<String, f64>,
            ip_elem_l: BTreeMap<String, BTreeMap<String, f64>>,
            ip_nl_elem: Vec<IpNlElemOut>,
            kappa_l: BTreeMap<String, f64>,
            kappa_elem_l: BTreeMap<String, BTreeMap<String, f64>>,
            kappa_exact: Vec<KappaExactEntryOut>,
        }

        #[derive(Serialize)]
        struct IpNlElemOut {
            element: String,
            n: u8,
            l: String,
            value: f64,
        }

        #[derive(Serialize)]
        struct KappaEndOut {
            element: String,
            n: u8,
            l: String,
        }

        #[derive(Serialize)]
        struct KappaExactEntryOut {
            a: KappaEndOut,
            b: KappaEndOut,
            value: f64,
        }

        // Helper to stringify LKind
        fn lkind_str(l: LKind) -> &'static str {
            match l {
                LKind::S => "S",
                LKind::P => "P",
                LKind::D => "D",
                LKind::F => "F",
            }
        }

        let mut out = ParamsTomlOut {
            ip_global: self.ip_global,
            kappa_global: self.kappa_global,
            ip_l: BTreeMap::new(),
            ip_elem_l: BTreeMap::new(),
            ip_nl_elem: Vec::new(),
            kappa_l: BTreeMap::new(),
            kappa_elem_l: BTreeMap::new(),
            kappa_exact: Vec::new(),
        };

        for (l, v) in &self.ip_l {
            out.ip_l.insert(lkind_str(*l).to_string(), *v);
        }

        for ((elem, l), v) in &self.ip_elem_l {
            out.ip_elem_l
                .entry(elem.clone())
                .or_default()
                .insert(lkind_str(*l).to_string(), *v);
        }

        for (k, v) in &self.ip_nl_elem {
            out.ip_nl_elem.push(IpNlElemOut {
                element: k.element.clone(),
                n: k.n,
                l: lkind_str(k.l).to_string(),
                value: *v,
            });
        }

        for ((l1, l2), v) in &self.kappa_l {
            let key = format!("{},{}", lkind_str(*l1), lkind_str(*l2));
            out.kappa_l.insert(key, *v);
        }

        for ((e1l1, e2l2), v) in &self.kappa_elem_l {
            let key1 = format!("{},{}", e1l1.0, lkind_str(e1l1.1));
            let key2 = format!("{},{}", e2l2.0, lkind_str(e2l2.1));
            out.kappa_elem_l.entry(key1).or_default().insert(key2, *v);
        }

        for (kk, v) in &self.kappa_exact {
            out.kappa_exact.push(KappaExactEntryOut {
                a: KappaEndOut {
                    element: kk.0.element.clone(),
                    n: kk.0.n,
                    l: lkind_str(kk.0.l).to_string(),
                },
                b: KappaEndOut {
                    element: kk.1.element.clone(),
                    n: kk.1.n,
                    l: lkind_str(kk.1.l).to_string(),
                },
                value: *v,
            });
        }

        Ok(toml::to_string_pretty(&out)?)
    }

    /// Save the parameters to a TOML file.
    pub fn save_to_toml_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let toml_str = self.to_toml_string()?;
        std::fs::write(path, toml_str)?;
        Ok(())
    }

    /// Save the parameters to a timestamped TOML file in `dir`.
    /// Returns the full path (as String) to the saved file.
    pub fn save_to_toml_timestamped(
        &self,
        dir: &str,
        prefix: &str, // e.g., "optimized"
    ) -> Result<String, Box<dyn std::error::Error>> {
        use chrono::Local;
        use std::path::{Path, PathBuf};

        // Ensure directory exists
        let dir_path = Path::new(dir);
        std::fs::create_dir_all(dir_path)?;

        // Local time stamp: YYYYMMDD_HHMMSS
        let ts = Local::now().format("%Y%m%d_%H%M%S").to_string();

        // Compose filename
        let filename = format!("{}_{}.toml", prefix, ts);
        let mut pathbuf = PathBuf::from(dir_path);
        pathbuf.push(filename);

        // Write
        let toml_str = self.to_toml_string()?;
        std::fs::write(&pathbuf, toml_str)?;

        Ok(pathbuf.to_string_lossy().into_owned())
    }
}
