// Basic Linear Algebra Utilities for GP calculations

export type Vector = number[];
export type Matrix = number[][];

// Create a zero matrix
export const zeros = (r: number, c: number): Matrix => {
  return Array.from({ length: r }, () => new Array(c).fill(0));
};

// Create an identity matrix
export const identity = (n: number): Matrix => {
  const res = zeros(n, n);
  for (let i = 0; i < n; i++) res[i][i] = 1;
  return res;
};

// Matrix multiplication: A * B
export const matMul = (A: Matrix, B: Matrix): Matrix => {
  const r1 = A.length;
  const c1 = A[0].length;
  const r2 = B.length;
  const c2 = B[0].length;

  if (c1 !== r2) throw new Error("Matrix dimensions mismatch for multiplication");

  const res = zeros(r1, c2);
  for (let i = 0; i < r1; i++) {
    for (let j = 0; j < c2; j++) {
      let sum = 0;
      for (let k = 0; k < c1; k++) {
        sum += A[i][k] * B[k][j];
      }
      res[i][j] = sum;
    }
  }
  return res;
};

// Matrix addition: A + B
export const matAdd = (A: Matrix, B: Matrix): Matrix => {
  const r = A.length;
  const c = A[0].length;
  const res = zeros(r, c);
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) {
      res[i][j] = A[i][j] + B[i][j];
    }
  }
  return res;
};

// Matrix subtraction: A - B
export const matSub = (A: Matrix, B: Matrix): Matrix => {
  const r = A.length;
  const c = A[0].length;
  const res = zeros(r, c);
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) {
      res[i][j] = A[i][j] - B[i][j];
    }
  }
  return res;
};

// Scale matrix by scalar
export const matScale = (A: Matrix, s: number): Matrix => {
  return A.map(row => row.map(val => val * s));
};

// Transpose matrix
export const transpose = (A: Matrix): Matrix => {
  const r = A.length;
  const c = A[0].length;
  const res = zeros(c, r);
  for (let i = 0; i < r; i++) {
    for (let j = 0; j < c; j++) {
      res[j][i] = A[i][j];
    }
  }
  return res;
};

// Gaussian Elimination for Matrix Inversion (A^-1)
// Note: Not the most numerically stable for large matrices, but sufficient for this demo (< 50 points)
export const inverse = (A: Matrix): Matrix => {
  const n = A.length;
  // Augment A with Identity
  const M = A.map((row, i) => [...row, ...identity(n)[i]]);

  // Forward elimination
  for (let i = 0; i < n; i++) {
    let pivot = M[i][i];
    // Basic pivot selection could be added here for stability
    
    for (let j = 0; j < 2 * n; j++) {
      M[i][j] /= pivot;
    }

    for (let k = 0; k < n; k++) {
      if (k !== i) {
        const factor = M[k][i];
        for (let j = 0; j < 2 * n; j++) {
          M[k][j] -= factor * M[i][j];
        }
      }
    }
  }

  // Extract inverse
  const res = zeros(n, n);
  for (let i = 0; i < n; i++) {
    res[i] = M[i].slice(n, 2 * n);
  }
  return res;
};
