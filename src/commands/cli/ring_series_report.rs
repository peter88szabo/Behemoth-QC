//! Printed report of a dRPA ring-series analysis (`method = HF dRPA-ring-series`).

use behemoth::correlation::ring_series::RingSeriesAnalysis;

pub(crate) fn print_ring_series(reference: &str, auxiliary: &str, frozen_core: usize, analysis: &RingSeriesAnalysis) {
    let a = analysis;
    let d = &a.static_diagnostic;
    let rho = d.rho;
    println!();
    println!("================================================================================");
    println!("  Direct-ring (dRPA) series analysis, {reference} reference");
    println!("================================================================================");
    println!("  integrals                 RI, auxiliary basis {auxiliary}");
    println!("  frozen core               {frozen_core} orbitals ({} electrons)", 2 * frozen_core);
    println!("  transitions               {}   auxiliaries {}   smallest gap {:.6} Eh", a.transitions, a.auxiliaries, a.smallest_gap);
    // Report the *effective* lengths. Both optional orders are capped by
    // the original series and dense checks can be skipped for memory.
    let last = a.scaled.len() - 1;
    crate::advanced::records::collect(|out| {
        let terms: Vec<_> = (2..=last).map(|m| serde_json::json!({
            "order": m, "energy_hartree": a.coefficient(m),
            "scaled_hartree": a.scaled[m],
        })).collect();
        out.insert("ring_series".into(), serde_json::json!({
            "rho": rho, "correlation_energy_hartree": a.e_drpa,
            "frozen_occupied_orbitals": frozen_core, "terms": terms,
        }));
    });
    println!("  original terms (orders)   m = 2 to {last} ({} coefficients)", last - 1);
    if let Some((n, _)) = a.conformal.sums.last() {
        println!("  mapped sums (map_order)   through w^{n}, using original terms through m = {n}");
    }
    match a.dense.recursion.len().checked_sub(1) {
        Some(m) if m >= 2 => println!("  ring-CCD (recursion_order) checks original terms through m = {m}"),
        _ => println!("  ring-CCD (recursion_order) skipped by dense_max or recursion_max"),
    }
    println!();
    println!("  Static diagnostic");
    println!("    rho = ||Q(0)||_2        {rho:.8}");
    println!("    radius R = 1/rho        {:.8}", 1.0 / rho);
    println!("    eps_max = 1 + rho       {:.8}", 1.0 + rho);
    println!("    degeneracy              {}   next eigenvalue {:.8}", d.degeneracy, d.next_eigenvalue);
    println!("    curvature c             {}", d.curvature.iter().map(|c| format!("{c:.6}")).collect::<Vec<_>>().join(" "));
    println!("    large-order amplitude A {:.10} Eh", d.amplitude);
    println!(
        "    ring series at full coupling: {}",
        if rho < 1.0 {
            "CONVERGES (rho < 1)"
        } else if rho == 1.0 {
            "CONVERGES on the boundary (rho = 1)"
        } else {
            "DIVERGES (rho > 1)"
        }
    );

    println!();
    println!("  Energies / Eh");
    println!("    E_dRPA, ACFD trace-log (sweep)        {:>18.12}", a.e_drpa);
    println!("    E_dRPA, coupling-strength integral    {:>18.12}   difference {:.1e}", a.e_drpa_coupling, a.e_drpa_coupling - a.e_drpa);
    if let Some(plasmon) = a.dense.e_drpa_plasmon {
        println!("    E_dRPA, plasmon (dense)               {:>18.12}   difference {:.1e}", plasmon, plasmon - a.e_drpa);
    }
    println!("    U_c, Galitskii-Migdal (dE/dl at 1)    {:>18.12}   minus finite difference {:.1e}", a.u_c, a.u_c_check);
    println!("    E^(2)                                 {:>18.12}", a.bounds.e2);
    if let Some(e2) = a.dense.e2_dense {
        println!("    E^(2), dense transition sum           {:>18.12}   difference {:.1e}", e2, e2 - a.bounds.e2);
    }
    println!("    E^(3)                                 {:>18.12}", a.bounds.e3);
    println!("    eta = E_dRPA / E^(2)                  {:>18.6}", a.bounds.eta);

    println!();
    println!("  Bounds on E_dRPA (hold whether or not the series converges)");
    println!("    moment bounds          {:.10} <= E_dRPA <= {:.10}", a.bounds.lower, a.bounds.upper);
    println!("    E^(2) <= E_dRPA <= g(rho) E^(2),  g(rho) = {:.6}:  {:.10} <= E <= {:.10}", a.bounds.g_rho, a.bounds.e2, a.bounds.g_rho * a.bounds.e2);
    println!("    all satisfied          {}", if a.bounds.satisfied { "yes" } else { "NO" });

    let r = &a.ratios;
    println!();
    println!("  Coefficient ratios");
    println!("    ratios monotone        {}", if r.monotone { "yes" } else { "NO" });
    match r.first_ratio_above_one {
        Some(m) => println!("    first ratio above one  order {m} (certifies divergence)"),
        None => println!("    first ratio above one  none through order {}", a.scaled.len() - 1),
    }
    println!("    last ratio             {:.6}   (tends to rho = {rho:.6})", r.last_ratio);
    println!("    Domb-Sykes rho         {:.6}   exponent {:.3} (expected 0.5)", r.rho_domb_sykes, r.exponent);
    println!("    |E^(m)| R^m m^1.5 / A                  {}", r.amplitude_ratio.iter().map(|(m, x)| format!("{m}: {x:.5}")).collect::<Vec<_>>().join("  "));
    println!("    same, {:>2} leading modes summed       {}", d.modes.len(), r.amplitude_ratio_multimode.iter().map(|(m, x)| format!("{m}: {x:.5}")).collect::<Vec<_>>().join("  "));

    if let Some(soft) = &a.soft_mode {
        println!();
        println!("  Soft mode of the coupling-scaled problem  C_l = D^2 + 2 l D^1/2 V D^1/2");
        println!("    lowest Omega^2 vanishes at l = {:.12}   (-R = {:.12}, relative difference {:.1e})", soft.lambda_zero, -1.0 / rho, soft.lambda_zero * rho + 1.0);
        println!("    {:>14}  {:>18}", "l", "lowest Omega^2");
        for (lambda, value) in &soft.scan {
            println!("    {lambda:>14.8}  {value:>18.10e}");
        }
    }

    println!();
    println!("  E(l), resummed (ACFD), at selected couplings");
    for (lambda, energy) in &a.energy_of_coupling {
        println!("    l = {lambda:>12.6}   E = {energy:>18.12}");
    }

    let c = &a.conformal;
    println!();
    println!("  Conformal resummation at l = 1 (exact rational transform), w1 = {:.6}", c.w1);
    println!("    {:>4}  {:>20}  {:>14}  {:>14}", "n", "mapped partial sum", "minus E_dRPA", "input bound");
    for (k, (n, sum)) in c.sums.iter().enumerate() {
        if *n <= 6 || n % 5 == 0 || k + 1 == c.sums.len() {
            let bound = c.input_error_bound.get(k).map(|(_, b)| format!("{b:.2e}")).unwrap_or_else(|| "-".to_string());
            println!("    {n:>4}  {sum:>20.12}  {:>14.3e}  {bound:>14}", sum - a.e_drpa);
        }
    }

    if let Some(g) = &a.grid_check {
        println!();
        println!("  Frequency grid check ({} points against half that)", g.points);
        println!("    change of E_dRPA {:.2e}, of U_c {:.2e}, relative change of E^({}) {:.2e}", g.change_e_drpa, g.change_u_c, a.scaled.len() - 1, g.relative_change_highest_order);
    }

    if a.dense.cycle_sums.len() > 2 {
        println!();
        println!("  Explicit transition-cycle sums with the Hurwitz gap kernel (no quadrature, no recursion)");
        println!("    E^(m) = (-1)^(m+1) 2^(m-2)/m sum V_p1p2 ... V_pmp1 S_m(D_p1..D_pm),  S_m = H_(m-2)/H_(m-1)");
        println!("    {:>4}  {:>20}  {:>20}  {:>10}  {:>20}  {:>10}", "m", "cycle sum / Eh", "sweep E^(m)", "rel. diff", "ring-CCD E^(m)", "rel. diff");
        for (m, cycle) in a.dense.cycle_sums.iter().enumerate().skip(2) {
            let sweep = a.coefficient(m);
            let (recursion, difference) = match a.dense.recursion.get(m) {
                Some(e) => (format!("{e:.12e}"), format!("{:.1e}", cycle / e - 1.0)),
                None => ("-".to_string(), "-".to_string()),
            };
            println!("    {m:>4}  {cycle:>20.12e}  {sweep:>20.12e}  {:>10.1e}  {recursion:>20}  {difference:>10}", cycle / sweep - 1.0);
        }
    }

    println!();
    println!("  Ring coefficients");
    println!("    {:>4}  {:>20}  {:>20}  {:>12}  {:>20}  {:>10}", "m", "E^(m) / Eh", "E^(m) / rho^m", "|ratio|", "ring-CCD E^(m)", "rel. diff");
    for m in 2..a.scaled.len() {
        let value = a.coefficient(m);
        let ratio = if m > 2 { format!("{:.6}", (a.scaled[m] / a.scaled[m - 1]).abs() * rho) } else { "-".to_string() };
        let (recursion, difference) = match a.dense.recursion.get(m) {
            Some(e) if m >= 2 && m < a.dense.recursion.len() => (format!("{e:.12e}"), format!("{:.1e}", value / e - 1.0)),
            _ => ("-".to_string(), "-".to_string()),
        };
        let shown = if value.is_finite() { format!("{value:.12e}") } else { "overflow".to_string() };
        println!("    {m:>4}  {shown:>20}  {:>20.12e}  {ratio:>12}  {recursion:>20}  {difference:>10}", a.scaled[m]);
    }

    if let Some(x) = &a.exchange {
        println!();
        println!("  phRPAx exchange analysis (RHF, static particle-hole kernel)");
        println!("    back door   mu_max(M+_S)        {:>12.6}   (direct rho {rho:.6}; never larger: {})", x.mu_max_singlet, if x.mu_max_below_rho { "yes" } else { "NO" });
        println!("    front doors tau_T / tau_S / tau_-  {:.6} / {:.6} / {:.6}", x.tau_triplet, x.tau_singlet, x.tau_minus);
        println!("    rho_x = {:.6}   R_x = {:.6}   dominant door: {}", x.rho_x, 1.0 / x.rho_x, x.door);
        println!("    regime      {}", x.regime);
        println!("    checks      max eig M+_T {:.1e}, max eig M- {:.1e} (both <= 0)", x.max_eigenvalue_triplet, x.max_eigenvalue_minus);
        println!("    E_MP2 (RI, same factors)            {:>18.12}", x.e_mp2);
        match x.e_rpax {
            Some(e) => println!("    E_phRPAx = 1/4 S + 3/4 T (plasmon)     {e:>18.12}"),
            None => println!("    E_phRPAx                               unstable channel (A - B or A + B failed the stability check)"),
        }
        let channel = |v: Option<f64>| v.map(|e| format!("{e:.12}")).unwrap_or_else(|| "unstable".to_string());
        println!("    channels (sum Omega - tr A)/2:  singlet {}   triplet {}", channel(x.channel_plasmon[0]), channel(x.channel_plasmon[1]));
        if !x.series.is_empty() {
            println!("    series with exchange: E^(2) - E_MP2 = {:.1e};  last signs {}", x.series[2] - x.e_mp2, x.signs);
            if let Some(value) = x.rho_x_two_step {
                println!("    rho_x from the two-step ratio    {value:.6}");
            }
            if let Some(value) = x.rho_x_domb_sykes {
                println!("    rho_x from Domb-Sykes            {value:.6} (sensitive to competing limits)");
            }
            println!("    {:>4}  {:>20}", "m", "E_x^(m) / Eh");
            for (m, e) in x.series.iter().enumerate().skip(2) {
                if m <= 10 || m % 5 == 0 || m + 1 == x.series.len() {
                    println!("    {m:>4}  {e:>20.12e}");
                }
            }
        }
        println!("    exchange-fraction flow (exchange integrals times xi)");
        println!("    {:>6}  {:>14}  {:>10}  {:>10}", "xi", "mu_max(M+_S)", "tau_S", "tau_T");
        for (xi, mu, ts, tt) in &x.exchange_flow {
            println!("    {xi:>6.2}  {mu:>14.6}  {ts:>10.6}  {tt:>10.6}");
        }
        println!("    coupling scan, lowest Omega^2 (singlet vanishes at -1/mu_max if positive, triplet at +1/tau_T)");
        println!("    {:>12}  {:>16}  {:>16}", "l", "singlet", "triplet");
        for (lambda, singlet, triplet) in &x.coupling_scan {
            if singlet.is_nan() || triplet.is_nan() {
                println!("    {lambda:>12.6}  A - B is not positive definite");
            } else {
                println!("    {lambda:>12.6}  {singlet:>16.8e}  {triplet:>16.8e}");
            }
        }
    }

    let t = &a.timings;
    println!();
    println!("  Ring-series timing summary");
    for (label, value) in [
        ("MO factors B_ia^P", t.factors),
        ("static diagnostic", t.static_diagnostic),
        ("frequency sweep", t.frequency_sweep),
        ("grid check (doubled sweep)", t.grid_check),
        ("dense plasmon and E^(2)", t.dense),
        ("soft mode", t.soft_mode),
        ("ring-CCD recursion", t.recursion),
        ("transition-cycle sums", t.cycle_sums),
        ("conformal sums", t.conformal),
        ("phRPAx exchange analysis", t.exchange),
    ] {
        println!("    {label:<30} {value:>10.3} s");
    }
    println!("    {:<30} {:>10.3} s", "Total wall (analysis)", t.total);
}
