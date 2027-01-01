use std::collections::HashMap;

pub struct AtomicNumbers {
    numbers: HashMap<String, u8>,
}

impl AtomicNumbers {
    pub fn new() -> Self {
        let mut numbers = HashMap::new();
        numbers.insert("H".to_string(), 1);
        numbers.insert("He".to_string(), 2);
        numbers.insert("Li".to_string(), 3);
        numbers.insert("Be".to_string(), 4);
        numbers.insert("B".to_string(), 5);
        numbers.insert("C".to_string(), 6);
        numbers.insert("N".to_string(), 7);
        numbers.insert("O".to_string(), 8);
        numbers.insert("F".to_string(), 9);
        numbers.insert("Ne".to_string(), 10);
        numbers.insert("Na".to_string(), 11);
        numbers.insert("Mg".to_string(), 12);
        numbers.insert("Al".to_string(), 13);
        numbers.insert("Si".to_string(), 14);
        numbers.insert("P".to_string(), 15);
        numbers.insert("S".to_string(), 16);
        numbers.insert("Cl".to_string(), 17);
        numbers.insert("Ar".to_string(), 18);
        numbers.insert("K".to_string(), 19);
        numbers.insert("Ca".to_string(), 20);
        numbers.insert("Sc".to_string(), 21);
        numbers.insert("Ti".to_string(), 22);
        numbers.insert("V".to_string(), 23);
        numbers.insert("Cr".to_string(), 24);
        numbers.insert("Mn".to_string(), 25);
        numbers.insert("Fe".to_string(), 26);
        numbers.insert("Co".to_string(), 27);
        numbers.insert("Ni".to_string(), 28);
        numbers.insert("Cu".to_string(), 29);
        numbers.insert("Zn".to_string(), 30);
        numbers.insert("Ga".to_string(), 31);
        numbers.insert("Ge".to_string(), 32);
        numbers.insert("As".to_string(), 33);
        numbers.insert("Se".to_string(), 34);
        numbers.insert("Br".to_string(), 35);
        numbers.insert("Kr".to_string(), 36);
        numbers.insert("Rb".to_string(), 37);
        numbers.insert("Sr".to_string(), 38);
        numbers.insert("Y".to_string(), 39);
        numbers.insert("Zr".to_string(), 40);
        numbers.insert("Nb".to_string(), 41);
        numbers.insert("Mo".to_string(), 42);
        numbers.insert("Tc".to_string(), 43);
        numbers.insert("Ru".to_string(), 44);
        numbers.insert("Rh".to_string(), 45);
        numbers.insert("Pd".to_string(), 46);
        numbers.insert("Ag".to_string(), 47);
        numbers.insert("Cd".to_string(), 48);
        numbers.insert("In".to_string(), 49);
        numbers.insert("Sn".to_string(), 50);
        numbers.insert("Sb".to_string(), 51);
        numbers.insert("Te".to_string(), 52);
        numbers.insert("I".to_string(), 53);
        numbers.insert("Xe".to_string(), 54);
        numbers.insert("Cs".to_string(), 55);
        numbers.insert("Ba".to_string(), 56);
        numbers.insert("La".to_string(), 57);
        numbers.insert("Ce".to_string(), 58);
        numbers.insert("Pr".to_string(), 59);
        numbers.insert("Nd".to_string(), 60);
        numbers.insert("Pm".to_string(), 61);
        numbers.insert("Sm".to_string(), 62);
        numbers.insert("Eu".to_string(), 63);
        numbers.insert("Gd".to_string(), 64);
        numbers.insert("Tb".to_string(), 65);
        numbers.insert("Dy".to_string(), 66);
        numbers.insert("Ho".to_string(), 67);
        numbers.insert("Er".to_string(), 68);
        numbers.insert("Tm".to_string(), 69);
        numbers.insert("Yb".to_string(), 70);
        numbers.insert("Lu".to_string(), 71);
        numbers.insert("Hf".to_string(), 72);
        numbers.insert("Ta".to_string(), 73);
        numbers.insert("W".to_string(), 74);
        numbers.insert("Re".to_string(), 75);
        numbers.insert("Os".to_string(), 76);
        numbers.insert("Ir".to_string(), 77);
        numbers.insert("Pt".to_string(), 78);
        numbers.insert("Au".to_string(), 79);
        numbers.insert("Hg".to_string(), 80);
        numbers.insert("Tl".to_string(), 81);
        numbers.insert("Pb".to_string(), 82);
        numbers.insert("Bi".to_string(), 83);
        numbers.insert("Po".to_string(), 84);
        numbers.insert("At".to_string(), 85);
        numbers.insert("Rn".to_string(), 86);

        // Additional non-f elements covered by the bundled ECP catalogue.
        numbers.insert("Fr".to_string(), 87);
        numbers.insert("Ra".to_string(), 88);
        numbers.insert("Rf".to_string(), 104);
        numbers.insert("Db".to_string(), 105);
        numbers.insert("Sg".to_string(), 106);
        numbers.insert("Bh".to_string(), 107);
        numbers.insert("Hs".to_string(), 108);
        numbers.insert("Mt".to_string(), 109);
        numbers.insert("Ds".to_string(), 110);
        numbers.insert("Rg".to_string(), 111);
        numbers.insert("Cn".to_string(), 112);
        numbers.insert("Nh".to_string(), 113);
        numbers.insert("Fl".to_string(), 114);
        numbers.insert("Mc".to_string(), 115);
        numbers.insert("Lv".to_string(), 116);
        numbers.insert("Ts".to_string(), 117);
        numbers.insert("Og".to_string(), 118);

        AtomicNumbers { numbers }
    }

    pub fn get_nproton(&self, symbol: &str) -> u8 {
        self.numbers.get(symbol).copied().unwrap_or_else(|| {
            println!(
                "Warning: Element {} not found in atomic numbers table!",
                symbol
            );
            0
        })
    }
}
