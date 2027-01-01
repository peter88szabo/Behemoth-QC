use super::{CalculationRequest, ElectronicMethod};

/// Frontend-specific handlers invoked by the library-owned method dispatcher.
///
/// Implementations may print CLI output, return structured Rust results, or
/// bridge to another frontend. The selected method and compatibility logic stay
/// independent of those presentation choices.
pub trait CalculationExecutor {
    type Output;
    type Error;

    fn run_xtb(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_tasi(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_hf(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_uhf(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_rohf(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_mp2(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_ump2(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_ri_mp2(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_ri_ump2(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_pccd(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_eom_ccsd(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_cc2(&mut self) -> Result<Self::Output, Self::Error>;
    /// Execute the exact or fitted neutral ADC(2) model in the request.
    fn run_adc2(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_ccsd(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_uccsd(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_unoslgpt2(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_rks(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_uks(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_lowspin_roks(&mut self) -> Result<Self::Output, Self::Error>;
    fn run_lowspin_rohf(&mut self) -> Result<Self::Output, Self::Error>;
}

pub fn execute_calculation<E: CalculationExecutor>(
    request: &CalculationRequest,
    executor: &mut E,
) -> Result<E::Output, E::Error> {
    match request.method {
        ElectronicMethod::Xtb => executor.run_xtb(),
        ElectronicMethod::Tasi => executor.run_tasi(),
        ElectronicMethod::Hf => executor.run_hf(),
        ElectronicMethod::Uhf => executor.run_uhf(),
        ElectronicMethod::Rohf => executor.run_rohf(),
        ElectronicMethod::Mp2 => executor.run_mp2(),
        ElectronicMethod::Ump2 => executor.run_ump2(),
        ElectronicMethod::RiMp2 => executor.run_ri_mp2(),
        ElectronicMethod::RiUmp2 => executor.run_ri_ump2(),
        ElectronicMethod::Pccd => executor.run_pccd(),
        ElectronicMethod::Cc2 | ElectronicMethod::RiCc2 => executor.run_cc2(),
        ElectronicMethod::Adc2 { .. } => executor.run_adc2(),
        ElectronicMethod::EomCcsd | ElectronicMethod::RiEomCcsd | ElectronicMethod::EomCcsdStar => executor.run_eom_ccsd(),
        ElectronicMethod::Ccsd | ElectronicMethod::CcsdT => executor.run_ccsd(),
        ElectronicMethod::Uccsd | ElectronicMethod::UccsdT => executor.run_uccsd(),
        ElectronicMethod::Unoslgpt2 => executor.run_unoslgpt2(),
        ElectronicMethod::Rks => executor.run_rks(),
        ElectronicMethod::Uks => executor.run_uks(),
        ElectronicMethod::Roks | ElectronicMethod::LowspinRoks => executor.run_lowspin_roks(),
        ElectronicMethod::LowspinRohf => executor.run_lowspin_rohf(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Recorder(ElectronicMethod);

    impl CalculationExecutor for Recorder {
        type Output = ElectronicMethod;
        type Error = ();

        fn run_xtb(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Xtb)
        }
        fn run_tasi(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Tasi)
        }
        fn run_hf(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Hf)
        }
        fn run_uhf(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Uhf)
        }
        fn run_rohf(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Rohf)
        }
        fn run_pccd(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Pccd)
        }
        fn run_eom_ccsd(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(self.0)
        }
        fn run_adc2(&mut self) -> Result<Self::Output, Self::Error> {
            assert!(matches!(self.0, ElectronicMethod::Adc2 { .. }));
            Ok(self.0)
        }
        fn run_cc2(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(self.0)
        }
        fn run_ccsd(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Ccsd)
        }

        fn run_uccsd(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Uccsd)
        }

        fn run_unoslgpt2(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Unoslgpt2)
        }
        fn run_mp2(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Mp2)
        }
        fn run_ump2(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Ump2)
        }
        fn run_ri_ump2(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::RiUmp2)
        }
        fn run_ri_mp2(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::RiMp2)
        }
        fn run_rks(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Rks)
        }
        fn run_uks(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::Uks)
        }
        fn run_lowspin_roks(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::LowspinRoks)
        }
        fn run_lowspin_rohf(&mut self) -> Result<Self::Output, Self::Error> {
            Ok(ElectronicMethod::LowspinRohf)
        }
    }

    #[test]
    fn dispatches_every_method_through_the_shared_request() {
        use crate::correlation::adc2::Adc2Scaling;
        for method in [
            ElectronicMethod::Xtb,
            ElectronicMethod::Tasi,
            ElectronicMethod::Hf,
            ElectronicMethod::Uhf,
            ElectronicMethod::Rohf,
            ElectronicMethod::Mp2,
            ElectronicMethod::Ump2,
            ElectronicMethod::RiMp2,
            ElectronicMethod::RiUmp2,
            ElectronicMethod::Cc2,
            ElectronicMethod::RiCc2,
            ElectronicMethod::Adc2 { scaling: Adc2Scaling::Standard, ri: false },
            ElectronicMethod::Adc2 { scaling: Adc2Scaling::Scs, ri: true },
            ElectronicMethod::Adc2 { scaling: Adc2Scaling::Sos, ri: true },
            ElectronicMethod::EomCcsd,
            ElectronicMethod::RiEomCcsd,
            ElectronicMethod::EomCcsdStar,
            ElectronicMethod::Rks,
            ElectronicMethod::Uks,
            ElectronicMethod::LowspinRoks,
            ElectronicMethod::LowspinRohf,
        ] {
            let request = CalculationRequest::new(method);
            let mut executor = Recorder(method);
            assert_eq!(execute_calculation(&request, &mut executor), Ok(method));
        }
    }
}
