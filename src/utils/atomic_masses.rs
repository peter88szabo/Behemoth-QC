use std::collections::HashMap;

pub struct AtomicMasses {
    masses: HashMap<String, f64>,
}

impl AtomicMasses {
    pub fn new() -> Self {
        let mut masses = HashMap::new();
        masses.insert("H".to_string(), 1.008);
        masses.insert("He".to_string(), 4.0026);
        masses.insert("Li".to_string(), 6.94);
        masses.insert("Be".to_string(), 9.0122);
        masses.insert("B".to_string(), 10.81);
        masses.insert("C".to_string(), 12.011);
        masses.insert("N".to_string(), 14.007);
        masses.insert("O".to_string(), 15.999);
        masses.insert("F".to_string(), 18.998);
        masses.insert("Ne".to_string(), 20.180);
        masses.insert("Na".to_string(), 22.990);
        masses.insert("Mg".to_string(), 24.305);
        masses.insert("Al".to_string(), 26.982);
        masses.insert("Si".to_string(), 28.085);
        masses.insert("P".to_string(), 30.974);
        masses.insert("S".to_string(), 32.06);
        masses.insert("Cl".to_string(), 35.45);
        masses.insert("Ar".to_string(), 39.948);
        masses.insert("K".to_string(), 39.098);
        masses.insert("Ca".to_string(), 40.078);
        masses.insert("Sc".to_string(), 44.956);
        masses.insert("Ti".to_string(), 47.867);
        masses.insert("V".to_string(), 50.942);
        masses.insert("Cr".to_string(), 51.996);
        masses.insert("Mn".to_string(), 54.938);
        masses.insert("Fe".to_string(), 55.845);
        masses.insert("Co".to_string(), 58.933);
        masses.insert("Ni".to_string(), 58.693);
        masses.insert("Cu".to_string(), 63.546);
        masses.insert("Zn".to_string(), 65.38);
        masses.insert("Ga".to_string(), 69.723);
        masses.insert("Ge".to_string(), 72.63);
        masses.insert("As".to_string(), 74.922);
        masses.insert("Se".to_string(), 78.971);
        masses.insert("Br".to_string(), 79.904);
        masses.insert("Kr".to_string(), 83.798);
        masses.insert("Rb".to_string(), 85.468);
        masses.insert("Sr".to_string(), 87.62);
        masses.insert("Y".to_string(), 88.906);
        masses.insert("Zr".to_string(), 91.224);
        masses.insert("Nb".to_string(), 92.906);
        masses.insert("Mo".to_string(), 95.95);
        masses.insert("Tc".to_string(), 98.0);
        masses.insert("Ru".to_string(), 101.07);
        masses.insert("Rh".to_string(), 102.91);
        masses.insert("Pd".to_string(), 106.42);
        masses.insert("Ag".to_string(), 107.87);
        masses.insert("Cd".to_string(), 112.41);
        masses.insert("In".to_string(), 114.82);
        masses.insert("Sn".to_string(), 118.71);
        masses.insert("Sb".to_string(), 121.76);
        masses.insert("Te".to_string(), 127.60);
        masses.insert("I".to_string(), 126.90);
        masses.insert("Xe".to_string(), 131.29);
        masses.insert("Cs".to_string(), 132.91);
        masses.insert("Ba".to_string(), 137.33);
        masses.insert("La".to_string(), 138.91);
        masses.insert("Ce".to_string(), 140.12);
        masses.insert("Pr".to_string(), 140.91);
        masses.insert("Nd".to_string(), 144.24);
        masses.insert("Pm".to_string(), 145.0);
        masses.insert("Sm".to_string(), 150.36);
        masses.insert("Eu".to_string(), 151.96);
        masses.insert("Gd".to_string(), 157.25);
        masses.insert("Tb".to_string(), 158.93);
        masses.insert("Dy".to_string(), 162.50);
        masses.insert("Ho".to_string(), 164.93);
        masses.insert("Er".to_string(), 167.26);
        masses.insert("Tm".to_string(), 168.93);
        masses.insert("Yb".to_string(), 173.05);
        masses.insert("Lu".to_string(), 174.97);
        masses.insert("Hf".to_string(), 178.49);
        masses.insert("Ta".to_string(), 180.95);
        masses.insert("W".to_string(), 183.84);
        masses.insert("Re".to_string(), 186.21);
        masses.insert("Os".to_string(), 190.23);
        masses.insert("Ir".to_string(), 192.22);
        masses.insert("Pt".to_string(), 195.08);
        masses.insert("Au".to_string(), 196.97);
        masses.insert("Hg".to_string(), 200.59);
        masses.insert("Tl".to_string(), 204.38);
        masses.insert("Pb".to_string(), 207.2);
        masses.insert("Bi".to_string(), 208.98);
        masses.insert("Po".to_string(), 209.0);
        masses.insert("At".to_string(), 210.0);
        masses.insert("Rn".to_string(), 222.0);

        // Representative isotope mass numbers (u), not standard atomic weights
        // or precision isotope masses: https://iupac.qmul.ac.uk/AtWt/ . These
        // radioactive elements have no natural-abundance average. Electronic
        // energies do not depend on these approximate nuclear masses.
        masses.insert("Fr".to_string(), 223.0);
        masses.insert("Ra".to_string(), 226.0);
        masses.insert("Rf".to_string(), 267.0);
        masses.insert("Db".to_string(), 270.0);
        masses.insert("Sg".to_string(), 269.0);
        masses.insert("Bh".to_string(), 270.0);
        masses.insert("Hs".to_string(), 270.0);
        masses.insert("Mt".to_string(), 278.0);
        masses.insert("Ds".to_string(), 281.0);
        masses.insert("Rg".to_string(), 281.0);
        masses.insert("Cn".to_string(), 285.0);
        masses.insert("Nh".to_string(), 286.0);
        masses.insert("Fl".to_string(), 289.0);
        masses.insert("Mc".to_string(), 289.0);
        masses.insert("Lv".to_string(), 293.0);
        masses.insert("Ts".to_string(), 293.0);
        masses.insert("Og".to_string(), 294.0);

        AtomicMasses { masses }
    }

    pub fn add_element(&mut self, element: &str, mass: f64) {
        self.masses.insert(element.to_string(), mass);
    }

    pub(crate) fn contains_element(&self, symbol: &str) -> bool { self.masses.contains_key(symbol) }

    pub fn get_mass(&self, element: &str) -> f64 {
        match self.masses.get(element) {
            Some(&mass) => mass,
            None => panic!("Element {} not found in atomic mass table!", element),
        }
    }

    // Function to get the vector of atomic masses for a vector of elements
    pub fn get_mass_vector(&self, elements: Vec<&str>) -> Vec<f64> {
        elements
            .iter()
            .map(|&element| {
                self.masses.get(element).copied().unwrap_or_else(|| {
                    println!(
                        "Warning: Element {} not found in atomic mass table!",
                        element
                    );
                    0.0
                })
            })
            .collect()
    }
}
