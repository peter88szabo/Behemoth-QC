pub fn get_cartesian_label(lvec: &[isize; 3]) -> String {
    match *lvec {
        [0, 0, 0] => "s".to_string(),

        // P
        [1, 0, 0] => "px".to_string(),
        [0, 1, 0] => "py".to_string(),
        [0, 0, 1] => "pz".to_string(),

        // D
        [2, 0, 0] => "dxx".to_string(),
        [1, 1, 0] => "dxy".to_string(),
        [1, 0, 1] => "dxz".to_string(),
        [0, 2, 0] => "dyy".to_string(),
        [0, 1, 1] => "dyz".to_string(),
        [0, 0, 2] => "dzz".to_string(),

        // F
        [3, 0, 0] => "fxxx".to_string(),
        [2, 1, 0] => "fxxy".to_string(),
        [2, 0, 1] => "fxxz".to_string(),
        [1, 2, 0] => "fxyy".to_string(),
        [1, 1, 1] => "fxyz".to_string(),
        [1, 0, 2] => "fxzz".to_string(),
        [0, 3, 0] => "fyyy".to_string(),
        [0, 2, 1] => "fyyz".to_string(),
        [0, 1, 2] => "fyzz".to_string(),
        [0, 0, 3] => "fzzz".to_string(),

        // G
        [4, 0, 0] => "gxxxx".to_string(),
        [3, 1, 0] => "gxxxy".to_string(),
        [3, 0, 1] => "gxxxz".to_string(),
        [2, 2, 0] => "gxxyy".to_string(),
        [2, 1, 1] => "gxxyz".to_string(),
        [2, 0, 2] => "gxxzz".to_string(),
        [1, 3, 0] => "gxyyy".to_string(),
        [1, 2, 1] => "gxyyz".to_string(),
        [1, 1, 2] => "gxyzz".to_string(),
        [1, 0, 3] => "gxzzz".to_string(),
        [0, 4, 0] => "gyyyy".to_string(),
        [0, 3, 1] => "gyyyz".to_string(),
        [0, 2, 2] => "gyyzz".to_string(),
        [0, 1, 3] => "gyzzz".to_string(),
        [0, 0, 4] => "gzzzz".to_string(),

        // H
        [5, 0, 0] => "hxxxxx".to_string(),
        [4, 1, 0] => "hxxxxy".to_string(),
        [4, 0, 1] => "hxxxxz".to_string(),
        [3, 2, 0] => "hxxxyy".to_string(),
        [3, 1, 1] => "hxxyz".to_string(),
        [3, 0, 2] => "hxxzz".to_string(),
        [2, 3, 0] => "hxxyyy".to_string(),
        [2, 2, 1] => "hxxyyz".to_string(),
        [2, 1, 2] => "hxxyzz".to_string(),
        [2, 0, 3] => "hxxzzz".to_string(),
        [1, 4, 0] => "hxyyyy".to_string(),
        [1, 3, 1] => "hxyyyz".to_string(),
        [1, 2, 2] => "hxyyzz".to_string(),
        [1, 1, 3] => "hxyzzz".to_string(),
        [1, 0, 4] => "hxzzzz".to_string(),
        [0, 5, 0] => "hyyyyy".to_string(),
        [0, 4, 1] => "hyyyyz".to_string(),
        [0, 3, 2] => "hyyyzz".to_string(),
        [0, 2, 3] => "hyyzzz".to_string(),
        [0, 1, 4] => "hyzzzz".to_string(),
        [0, 0, 5] => "hzzzzz".to_string(),

        _ => format!("L{}{}{}", lvec[0], lvec[1], lvec[2]),
    }
}
