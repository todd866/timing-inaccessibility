/// Zero-dependency linear algebra and statistics utilities:
/// - Cyclic Jacobi symmetric eigensolver (with optional eigenvectors for engine tests)
/// - Hermitian matrix eigensolver via 2N x 2N real block embedding
/// - Participation ratio D_eff = (sum lambda)^2 / (sum lambda^2)
/// - Ordinary least squares linear regression with R^2

#[derive(Clone, Debug)]
pub struct EigenDecomp {
    pub values: Vec<f64>,
    #[allow(dead_code)]
    pub vectors: Vec<f64>, // column-major n x n: v_k(i) = vectors[i * n + k]
}

/// Cyclic Jacobi diagonalization of a real symmetric n x n matrix (row-major).
/// Returns eigenvalues sorted descending and orthogonal eigenvectors.
pub fn jacobi_symmetric(mat: &[f64], n: usize) -> EigenDecomp {
    assert_eq!(mat.len(), n * n);
    let mut a = mat.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 80;
    let eps = 1e-14_f64;

    for _ in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off < eps {
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= eps * 1e-2 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                // Update diagonal elements
                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                // Update off-diagonal elements
                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let new_rp = c * arp - s * arq;
                        let new_rq = s * arp + c * arq;
                        a[r * n + p] = new_rp;
                        a[p * n + r] = new_rp;
                        a[r * n + q] = new_rq;
                        a[q * n + r] = new_rq;
                    }
                }

                // Accumulate eigenvectors
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut idx: Vec<usize> = (0..n).collect();
    let diag: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    idx.sort_by(|&i, &j| diag[j].total_cmp(&diag[i]));

    let mut values = Vec::with_capacity(n);
    let mut vectors = vec![0.0_f64; n * n];
    for (col_new, &col_old) in idx.iter().enumerate() {
        values.push(diag[col_old]);
        for row in 0..n {
            vectors[row * n + col_new] = v[row * n + col_old];
        }
    }
    EigenDecomp { values, vectors }
}

/// Eigenvalues of an n x n complex Hermitian matrix `H = Re + i Im`
/// (with `Re` symmetric and `Im` skew-symmetric), via its 2n x 2n real symmetric block
/// `[[Re, -Im], [Im, Re]]`, where every eigenvalue of `H` appears with multiplicity 2.
pub fn hermitian_eigenvalues(re: &[f64], im: &[f64], n: usize) -> Vec<f64> {
    assert_eq!(re.len(), n * n);
    assert_eq!(im.len(), n * n);
    let m = 2 * n;
    let mut block = vec![0.0_f64; m * m];
    for i in 0..n {
        for j in 0..n {
            let r = re[i * n + j];
            let g = im[i * n + j];
            block[i * m + j] = r;
            block[i * m + (n + j)] = -g;
            block[(n + i) * m + j] = g;
            block[(n + i) * m + (n + j)] = r;
        }
    }
    let decomp = jacobi_symmetric(&block, m);
    // Pair adjacent duplicates (average each pair for numerical cleanliness)
    let mut eigs = Vec::with_capacity(n);
    for k in 0..n {
        eigs.push(0.5 * (decomp.values[2 * k] + decomp.values[2 * k + 1]));
    }
    eigs
}

/// Participation ratio D_eff = (sum_i lambda_i)^2 / (sum_i lambda_i^2).
pub fn participation_ratio(eigs: &[f64]) -> f64 {
    let sum: f64 = eigs.iter().sum();
    let sum_sq: f64 = eigs.iter().map(|x| x * x).sum();
    if sum_sq == 0.0 {
        0.0
    } else {
        (sum * sum) / sum_sq
    }
}

/// Sample covariance matrix of T observations of dim M (obs stored row-major T x M).
pub fn sample_covariance(obs: &[f64], t_len: usize, m: usize) -> Vec<f64> {
    assert_eq!(obs.len(), t_len * m);
    assert!(t_len >= 2);
    let mut mean = vec![0.0_f64; m];
    for t in 0..t_len {
        let row = &obs[t * m..(t + 1) * m];
        for j in 0..m {
            mean[j] += row[j];
        }
    }
    let inv_t = 1.0 / (t_len as f64);
    for j in 0..m {
        mean[j] *= inv_t;
    }
    let mut cov = vec![0.0_f64; m * m];
    let inv_tm1 = 1.0 / ((t_len - 1) as f64);
    for t in 0..t_len {
        let row = &obs[t * m..(t + 1) * m];
        for i in 0..m {
            let di = row[i] - mean[i];
            for j in i..m {
                let dj = row[j] - mean[j];
                cov[i * m + j] += di * dj;
            }
        }
    }
    for i in 0..m {
        for j in i..m {
            let v = cov[i * m + j] * inv_tm1;
            cov[i * m + j] = v;
            cov[j * m + i] = v;
        }
    }
    cov
}

#[derive(Clone, Debug)]
pub struct OlsFit {
    pub slope: f64,
    pub intercept: f64,
    pub r2: f64,
}

/// Ordinary least squares linear regression `y = slope * x + intercept`.
pub fn ols_fit(xs: &[f64], ys: &[f64]) -> OlsFit {
    assert_eq!(xs.len(), ys.len());
    assert!(xs.len() >= 2);
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut syy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let ss_res: f64 = xs
        .iter()
        .zip(ys.iter())
        .map(|(&x, &y)| {
            let err = y - (slope * x + intercept);
            err * err
        })
        .sum();
    let r2 = if syy == 0.0 { 1.0 } else { 1.0 - ss_res / syy };
    OlsFit {
        slope,
        intercept,
        r2,
    }
}

/// Median of a non-empty slice of finite f64 values.
pub fn median(vals: &[f64]) -> f64 {
    assert!(!vals.is_empty());
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let k = s.len();
    if k % 2 == 1 {
        s[k / 2]
    } else {
        0.5 * (s[k / 2 - 1] + s[k / 2])
    }
}
