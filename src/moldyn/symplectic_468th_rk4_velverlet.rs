fn energy(mass: &[f64], q: &[f64], p: &[f64]) -> (f64,f64,f64) {

   let epot = potential_energy(&q);
   let ekin  = 0.5 * p 
                  .iter()
                  .zip(mass.iter())
                  .map(|(&p, &mass)| p * p / mass)
                  .sum::<f64>();
   let etot = ekin + epot;

   return(ekin, epot, etot);

}

fn velocity_verlet(dt: f64, mass: &[f64], q: &mut [f64], p: &mut [f64]) {
   let nd = q.len();

   for i in 0..nd {
       p[i] += 0.5*force_comp(&q, i) * dt;
       q[i] += p[i]/mass[i] * dt;
       p[i] += 0.5*force_comp(&q, i) * dt;
   }
}


fn runge_kutta_4th(dt: f64, mass: &[f64], q: &mut [f64], p: &mut [f64]) {
   let nd = q.len();

   let q_old: Vec<f64> = q.to_vec();
   let p_old: Vec<f64> = p.to_vec();

   let mut f1 = vec![0.0; nd];
   let mut f2 = vec![0.0; nd];
   let mut f3 = vec![0.0; nd];
   let mut f4 = vec![0.0; nd];

   let mut g1 = vec![0.0; nd];
   let mut g2 = vec![0.0; nd];
   let mut g3 = vec![0.0; nd];
   let mut g4 = vec![0.0; nd];


   for i in 0..nd {
       g1[i] = p[i]/mass[i];
       f1[i] = force_comp(&q, i);

       q[i] = q_old[i] + 0.5*g1[i] * dt;
       p[i] = p_old[i] + 0.5*f1[i] * dt;

       g2[i] = p[i]/mass[i];
       f2[i] = force_comp(&q, i);

       q[i] = q_old[i] + 0.5*g2[i] * dt;
       p[i] = p_old[i] + 0.5*f2[i] * dt;

       g3[i] = p[i]/mass[i];
       f3[i] = force_comp(&q, i);

       q[i] = q_old[i] + g3[i] * dt;
       p[i] = p_old[i] + f3[i] * dt;

       g4[i] = p[i]/mass[i];
       f4[i] = force_comp(&q, i);

     //Coordinates and Momenta at the and of propagation:
       q[i] = q_old[i] + dt *(g1[i] + 2.0*(g2[i] +g3[i]) + g4[i])/6.0;
       p[i] = p_old[i] + dt *(f1[i] + 2.0*(f2[i] +f3[i]) + f4[i])/6.0;
   }
}

fn symplectic_4_6_8th(order: usize, dt: f64, mass: &[f64], q: &mut [f64], p: &mut [f64]) {
   //Ref 4th order: Qin, M., Wang, D., Zhang, M. J. Comp. Math.,1991, 9: pp211—221
   //Ref 6th and 8th: H. Yoshida, Physics Letters A. 1990, 150, pp 262.

   let nd: usize = q.len();

   let (nsym, dd, cc) = allocate_symplectic(order);

   for i in 0..nd{
       for j in 0..nsym {
          q[i] += cc[j] * p[i]/mass[i] * dt;

          p[i] += dd[j] * force_comp(&q, i) * dt;
       }

       q[i] += cc[nsym] * p[i]/mass[i] * dt;
   }

}

fn allocate_symplectic(order: usize) -> (usize, Vec<f64>, Vec<f64>){
   if order == 4 {
     //Ref 4th order: Qin, M., Wang, D., Zhang, M. J. Comp. Math.,1991, 9: pp211—221
       let expon = 1.0/3.0;
       let ax = f64::powf(2.0, expon)  + f64::powf(0.5, expon);
    
       let dd = vec![(2.0 + ax)/3.0,
                    -(1.0 + 2.0 * ax)/3.0,
                     (2.0 + ax)/3.0];

       let cc = vec![(2.0 + ax)/6.0, 
                     (1.0 - ax)/6.0, 
                     (1.0 - ax)/6.0,
                     (2.0 + ax)/6.0];

       let nsym: usize = 3;

       return(nsym, dd, cc);

   } else if order == 6 {
     //Ref 6th and 8th: H. Yoshida, Physics Letters A. 1990, 150, pp 262.
     //A-solution from Yoshida:
       let w1 = -1.17767998417887;
       let w2 =  0.235573213359357;
       let w3 =  0.784513610477560;
       let w4 =  1.0 - 2.0 * (w1+w2+w3);
     //B-solution from Yoshida:
     //let w1  = -0.213228522200144e1
     //let w2  =  0.426068187079180e-2
     //let w3  =  0.143984816797678e1
     //let w4 =  1.0 - 2.0 * (w1+w2+w3);

       let wi: [f64; 4] = [w1, w2, w3, w4];
 
       let dd = vec![wi[2],
                     wi[1],
                     wi[0],
                     wi[3],
                     wi[0],
                     wi[1],
                     wi[2]];
       
       let cc = vec![0.5 *  wi[2],
                     0.5 * (wi[2] + wi[1]),
                     0.5 * (wi[1] + wi[0]),
                     0.5 * (wi[0] + wi[3]),
                     0.5 * (wi[0] + wi[3]),
                     0.5 * (wi[1] + wi[0]),
                     0.5 * (wi[2] + wi[1]),
                     0.5 *  wi[2]];
       let nsym=7;

       return(nsym, dd, cc);
   } else if order == 8 {
     //Ref 6th and 8th: H. Yoshida, Physics Letters A. 1990, 150, pp 262.

     //solution A from Yoshida:
     //w1  = -0.161582374150097e1
     //w2  = -0.244699182370524e1
     //w3  = -0.716989419708120e-2
     //w4  =  0.244002732616735e1
     //w5  =  0.157739928123617e0
     //w6  =  0.182020630970714e1
     //w7  =  0.104242620869991e1
     //w8  =  1.0 - 2.0*(w1 + w2 + w3 + w4 + w5 + w6 + w7)
     //solution-D:
       let w1  =  0.102799849391985e0;
       let w2  = -0.196061023297549e1;
       let w3  =  0.193813913762276e1;
       let w4  = -0.158240635368243e0;
       let w5  = -0.144485223686048e1;
       let w6  =  0.253693336566229e0;
       let w7  =  0.914844246229740e0;
       let w8  =  1.0 - 2.0 * (w1 + w2 + w3 + w4 + w5 + w6 + w7);

       let wi: [f64; 8] = [w1, w2, w3, w4, w5, w6, w7, w8];

       let dd = vec![wi[6],
                     wi[5],
                     wi[4],
                     wi[3],
                     wi[2],
                     wi[1],
                     wi[0],
                     wi[7],
                     wi[0],
                     wi[1],
                     wi[2],
                     wi[3],
                     wi[4],
                     wi[5],
                     wi[6]];

       let cc = vec![0.5 *  wi[6],
                     0.5 * (wi[6] + wi[5]),
                     0.5 * (wi[5] + wi[4]),
                     0.5 * (wi[4] + wi[3]),
                     0.5 * (wi[3] + wi[2]),
                     0.5 * (wi[2] + wi[1]),
                     0.5 * (wi[1] + wi[0]),
                     0.5 * (wi[0] + wi[7]),
                     0.5 * (wi[0] + wi[7]),
                     0.5 * (wi[1] + wi[0]),
                     0.5 * (wi[2] + wi[1]),
                     0.5 * (wi[3] + wi[2]),
                     0.5 * (wi[4] + wi[3]),
                     0.5 * (wi[5] + wi[4]),
                     0.5 * (wi[6] + wi[5]),
                     0.5 *  wi[6]];

       let nsym: usize = 15;

       return(nsym, dd, cc);
   } else{
       panic!("Wrong order in Symplectic!");
   }

}

fn force_comp(q: &[f64], i: usize) -> f64 {
    let k = 0.1; 
    let q_eq = 0.0; 
                      
    let force_i = -k * (q[i] - q_eq);

    return force_i;
}

fn potential_energy(q: &[f64]) -> f64{

    let k = 0.1;
    let q_eq = 0.0;

    let vpot = q.iter().map(|&q| 0.5 * k * (q - q_eq).powi(2)).sum::<f64>();

    return vpot;
}

fn main() {

    let ndim: usize = 3;

    let mass = vec![2000.0, 2000.0, 4000.0]; 

    let mut q = vec![0.0; ndim]; 
    let mut p = vec![1.0; ndim]; 

    let dt = 1.0; 
    let nstep = 2000_000; 

    let (ekin_i, epot_i, etot_i) = energy(&mass, &q, &p);
    for _i in 0..nstep{
       velocity_verlet(dt, &mass, &mut q, &mut p);
       //let time = (i as f64) * dt;
    }
    let (ekin_f, epot_f, etot_f) = energy(&mass, &q, &p);
    let de = etot_f - etot_i;
    println!("Vel-Verlet:    {:>16.10} {:>16.10} {:>16.10}  {:>16.10} {:>16.10} {:>16.10} {:>15.10}", q[0], q[1], q[2], p[0], p[1], p[2], de);

    let mut q = vec![0.0; ndim];
    let mut p = vec![1.0; ndim];

    let (ekin_i, epot_i, etot_i) = energy(&mass, &q, &p);
    for _i in 0..nstep{
       runge_kutta_4th(dt, &mass, &mut q, &mut p);
       //let time = (i as f64) * dt;
    }
    let (ekin_f, epot_f, etot_f) = energy(&mass, &q, &p);
    let de = etot_f - etot_i;
    println!("RK4:          {:>16.10} {:>16.10} {:>16.10}  {:>16.10} {:>16.10} {:>16.10} {:>15.10}", q[0], q[1], q[2], p[0], p[1], p[2], de);

    let mut q = vec![0.0; ndim];
    let mut p = vec![1.0; ndim];

    let order = 4;
    let (ekin_i, epot_i, etot_i) = energy(&mass, &q, &p);
    for _i in 0..nstep{
       symplectic_4_6_8th(order, dt, &mass, &mut q, &mut p);
       //let time = (i as f64) * dt;
    }
    let (ekin_f, epot_f, etot_f) = energy(&mass, &q, &p);
    let de = etot_f - etot_i;
    println!("Symplectic-4: {:>16.10} {:>16.10} {:>16.10}  {:>16.10} {:>16.10} {:>16.10} {:>15.10}", q[0], q[1], q[2], p[0], p[1], p[2], de);


    let mut q = vec![0.0; ndim];
    let mut p = vec![1.0; ndim];

    let order = 6;
    let (ekin_i, epot_i, etot_i) = energy(&mass, &q, &p);
    for _i in 0..nstep{
       symplectic_4_6_8th(order, dt, &mass, &mut q, &mut p);
       //let time = (i as f64) * dt;
    }
    let (ekin_f, epot_f, etot_f) = energy(&mass, &q, &p);
    let de = etot_f - etot_i;
    println!("Symplectic-6: {:>16.10} {:>16.10} {:>16.10}  {:>16.10} {:>16.10} {:>16.10} {:>15.10}", q[0], q[1], q[2], p[0], p[1], p[2], de);


    let mut q = vec![0.0; ndim];
    let mut p = vec![1.0; ndim];

    let order = 8;
    let (ekin_i, epot_i, etot_i) = energy(&mass, &q, &p);
    for _i in 0..nstep{
       symplectic_4_6_8th(order, dt, &mass, &mut q, &mut p);
       //let time = (i as f64) * dt;
    }
    let (ekin_f, epot_f, etot_f) = energy(&mass, &q, &p);
    let de = etot_f - etot_i;
    println!("Symplectic-8: {:>16.10} {:>16.10} {:>16.10}  {:>16.10} {:>16.10} {:>16.10} {:>15.10}", q[0], q[1], q[2], p[0], p[1], p[2], de);

}

                        
                            
                            
