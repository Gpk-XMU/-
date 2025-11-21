import { Matrix, matAdd, matMul, inverse, transpose, identity, zeros } from './linearAlgebra';

// RBF Kernel (Radial Basis Function)
// k(x1, x2) = sigma^2 * exp(- (x1 - x2)^2 / (2 * l^2))
const kernel = (x1: number, x2: number, l: number = 1.0, sigma: number = 1.0): number => {
  const distSq = (x1 - x2) ** 2;
  return (sigma ** 2) * Math.exp(-distSq / (2 * (l ** 2)));
};

// Compute Covariance Matrix K(X, X')
const computeCovarianceMatrix = (X1: number[], X2: number[], l: number = 1.0): Matrix => {
  const n1 = X1.length;
  const n2 = X2.length;
  const K = zeros(n1, n2);

  for (let i = 0; i < n1; i++) {
    for (let j = 0; j < n2; j++) {
      K[i][j] = kernel(X1[i], X2[j], l);
    }
  }
  return K;
};

export interface GPResult {
  means: number[];
  stdDevs: number[];
}

// Main GP Inference Function
export const predictGP = (
  trainX: number[],
  trainY: number[],
  testX: number[],
  l: number = 0.5, // Length scale
  noise: number = 0.01 // Observation noise (jitter)
): GPResult => {
  const nTrain = trainX.length;
  const nTest = testX.length;

  if (nTrain === 0) {
    // Prior (before any data)
    return {
      means: new Array(nTest).fill(0),
      stdDevs: new Array(nTest).fill(1), // Standard prior variance = 1
    };
  }

  // K(X_train, X_train) + noise * I
  const K = computeCovarianceMatrix(trainX, trainX, l);
  const K_noisy = matAdd(K, matAdd(zeros(nTrain, nTrain), identity(nTrain).map(row => row.map(v => v * noise))));
  
  // Inverse of K
  const K_inv = inverse(K_noisy);

  // K(X_train, X_test)
  const K_s = computeCovarianceMatrix(trainX, testX, l); // (nTrain x nTest)
  
  // K(X_test, X_test) - diagonal only needed for variance usually, but let's compute full diag
  // We only really need the diagonal of the posterior covariance for confidence intervals
  
  // Calculate Mean: mu = K_s.T * K_inv * Y
  const K_s_T = transpose(K_s); // (nTest x nTrain)
  const Y_vec = trainY.map(y => [y]); // (nTrain x 1)
  
  const meanMatrix = matMul(matMul(K_s_T, K_inv), Y_vec); // (nTest x 1)
  const means = meanMatrix.map(row => row[0]);

  // Calculate Variance: Sigma = K(test, test) - K_s.T * K_inv * K_s
  // We only need the diagonal elements for confidence intervals
  const stdDevs: number[] = [];

  // Optimization: Don't compute full K_ss matrix, just diagonals and the quadratic term per point
  // var(x*) = k(x*, x*) - k(x*, X) * K_inv * k(X, x*)
  
  // Precompute intermediate product: V = K_inv * K_s
  const V = matMul(K_inv, K_s); // (nTrain x nTest)

  for (let i = 0; i < nTest; i++) {
    const k_star_star = kernel(testX[i], testX[i], l); // Prior variance at point i
    
    // Compute dot product of i-th column of K_s and i-th column of V
    // (K_s_T row i) dot (V col i)
    let varianceReduction = 0;
    for (let j = 0; j < nTrain; j++) {
      varianceReduction += K_s[j][i] * V[j][i];
    }

    const variance = Math.max(0, k_star_star - varianceReduction);
    stdDevs.push(Math.sqrt(variance));
  }

  return { means, stdDevs };
};
