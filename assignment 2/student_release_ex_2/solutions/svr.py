# ---------- epsilon_svr.py ----------
import cvxopt
import numpy as np


########### TO-DO ###########
# Implement the methods marked with "BEGINNING OF YOUR CODE" and "END OF YOUR CODE":
# fit(), predict()
# Do not change the function signatures
# Do not change any other code
#############################

class EpsilonSVR:
    """
    ε-Support Vector Regression (dual form).

    This implementation works only with sklearn-compatible kernels.
    The kernel must be a callable with signature
        K(X, Y) -> ndarray of shape (len(X), len(Y)),
    e.g. an instance from sklearn.gaussian_process.kernels (RBF, Matern, etc.).

    Dual optimization problem
    -------------------------
    Given training data {(x_i, y_i)}_{i=1..n}, we solve for alpha, alpha* ∈ R^n:

        minimize   1/2 (alpha - alpha*)^T K (alpha - alpha*) + epsilon 1^T (alpha + alpha*) - y^T (alpha - alpha*)
        subject to 0 ≤ alpha_i ≤ C,
                   0 ≤ alpha*_i ≤ C,
                   1^T (alpha - alpha*) = 0.

    Here K is the kernel Gram matrix. The solution defines coefficients
    (alpha - alpha*) that weight support vectors in the prediction.

    Prediction
    ----------
    For a test point x,
        f(x) = Σ_i (alpha_i - alpha*_i) K(x_i, x) + b.

    Notes
    -----
    * C > 0 is the box constraint (upper bound on alpha, alpha*): larger C penalizes
      errors outside the epsilon-tube more strongly, i.e. weaker regularization.
    * epsilon ≥ 0 defines the “epsilon-insensitive” zone around targets y_i where
      deviations incur no loss.
    * Input normalization (scaling by max norm) can be enabled for
      numerical stability.
    """

    def __init__(self, C=1.0, epsilon=0.1, kernel=None, normalize=True):
        if kernel is None:
            raise ValueError("Provide an sklearn-compatible kernel instance (callable K(X, Y)).")
        self.C = float(C)
        self.epsilon = float(epsilon)
        self.__sk_kernel = kernel
        self.__normalize = bool(normalize)

        # Learned params
        self.__a = None  # a
        self.__a_star = None  # a*
        self.__coef = None  # (a - a*)
        self.__bias = 0.0
        self.__training_X = None  # numpy, scaled if normalize=True
        self.__norm = 1.0
        self.__support_mask = None  # boolean mask over training samples

    # ---- Sklearn-kernel bridge ----
    def _kernel(self, X1_np, X2_np):
        return self.__sk_kernel(X1_np, X2_np)

    def fit(self, X, y):
        """
        Fit ε-SVR in the dual form using quadratic programming.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training input vectors.
        y : array-like of shape (n_samples,)
            Training target values.

        Task
        ----
        * Optionally normalize X for stability.
        * Build the kernel Gram matrix K(X, X).
        * Formulate the dual quadratic program in variables z = [alpha; alpha*].
        * Solve with a QP solver (e.g. cvxopt).
        * Extract alpha, alpha*, coefficients (alpha - alpha*), and identify support vectors.
        * Compute bias b from KKT conditions using near-margin samples.

        Returns
        -------
        self : EpsilonSVR
            Fitted model with dual variables and bias stored.
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        n, _ = X.shape

        # *****BEGINNING OF YOUR CODE (DO NOT DELETE THIS LINE)*****

        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
        if len(y) != X.shape[0]:
            raise ValueError("X and y must contain the same number of samples.")
        if X.shape[0] == 0:
            raise ValueError("At least one training sample is required.")
        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("X and y must contain only finite values.")
        if self.C <= 0:
            raise ValueError("C must be greater than 0.")
        if self.epsilon < 0:
            raise ValueError("epsilon must be non-negative.")


        self.__norm = 1.0
        if self.__normalize:
            self.__norm = float(np.max(np.linalg.norm(X, axis=1)))
            if self.__norm == 0.0:
                self.__norm = 1.0
        X_scaled = X / self.__norm
        self.__training_X = X_scaled


        K = np.asarray(self._kernel(X_scaled, X_scaled), dtype=np.float64)
        if K.shape != (n, n):
            raise ValueError("The kernel must return an (n_samples, n_samples) matrix.")

        K = 0.5 * (K + K.T)


        P = np.block([[K, -K], [-K, K]])
        P = 0.5 * (P + P.T)
        q = np.concatenate((self.epsilon - y, self.epsilon + y))

        G = np.vstack((-np.eye(2 * n), np.eye(2 * n)))
        h = np.concatenate((np.zeros(2 * n), np.full(2 * n, self.C)))

        A = np.concatenate((np.ones(n), -np.ones(n))).reshape(1, -1)
        b_eq = np.zeros(1)


        old_progress = cvxopt.solvers.options.get("show_progress", True)
        cvxopt.solvers.options["show_progress"] = False
        try:
            solution = cvxopt.solvers.qp(
                cvxopt.matrix(P, tc="d"),
                cvxopt.matrix(q, tc="d"),
                cvxopt.matrix(G, tc="d"),
                cvxopt.matrix(h, tc="d"),
                cvxopt.matrix(A, tc="d"),
                cvxopt.matrix(b_eq, tc="d"),
            )
        finally:
            cvxopt.solvers.options["show_progress"] = old_progress

        if solution["status"] != "optimal":
            raise RuntimeError(
                "SVR quadratic optimization did not converge: "
                + str(solution["status"])
            )

        z = np.asarray(solution["x"], dtype=np.float64).ravel()
        self.__a = z[:n]
        self.__a_star = z[n:]
        self.__coef = self.__a - self.__a_star

        tol = 1e-6
        self.__support_mask = (self.__a + self.__a_star) > tol


        fitted_without_bias = K @ self.__coef
        free_alpha = (self.__a > tol) & (self.__a < self.C - tol)
        free_alpha_star = (self.__a_star > tol) & (self.__a_star < self.C - tol)

        bias_candidates = np.concatenate((
            y[free_alpha] - fitted_without_bias[free_alpha] - self.epsilon,
            y[free_alpha_star] - fitted_without_bias[free_alpha_star] + self.epsilon,
        ))


        if bias_candidates.size == 0:
            active_alpha = self.__a > tol
            active_alpha_star = self.__a_star > tol
            bias_candidates = np.concatenate((
                y[active_alpha] - fitted_without_bias[active_alpha] - self.epsilon,
                y[active_alpha_star] - fitted_without_bias[active_alpha_star] + self.epsilon,
            ))
        self.__bias = float(np.median(bias_candidates)) if bias_candidates.size else float(np.mean(y))
        # *****END OF YOUR CODE (DO NOT DELETE THIS LINE)*****

        return self

    def _k_train_test(self, Xtest_scaled):
        return self._kernel(self.__training_X, Xtest_scaled)  # (n_train, n_test)

    def predict(self, X):
        """
        Predict regression outputs for new data using the dual form.

        For each test point x, compute:
            f(x) = Σ_i (alpha_i - alpha*_i) K(x_i, x) + b,
        where the sum runs over support vectors.

        Parameters
        ----------
        X : array-like of shape (m, n_features)
            Test input vectors.

        Returns
        -------
        y_pred : np.ndarray of shape (m,)
            Predicted target values.
        """

        if self.__coef is None:
            raise RuntimeError("Model is not fit yet.")

        X = np.asarray(X, dtype=np.float64)

        # *****BEGINNING OF YOUR CODE (DO NOT DELETE THIS LINE)*****
        if X.ndim == 1:
            X = X.reshape(1, -1)
        if X.ndim != 2:
            raise ValueError("X must be a 2D array of shape (n_samples, n_features).")
        if X.shape[1] != self.__training_X.shape[1]:
            raise ValueError("X has a different number of features than the training data.")
        if not np.all(np.isfinite(X)):
            raise ValueError("X must contain only finite values.")


        X_scaled = X / self.__norm


        K_train_test = np.asarray(self._k_train_test(X_scaled), dtype=np.float64)
        if K_train_test.shape != (self.__training_X.shape[0], X.shape[0]):
            raise ValueError("The kernel must return an (n_train, n_test) matrix.")
        y_pred = self.__coef @ K_train_test + self.__bias
        # *****END OF YOUR CODE (DO NOT DELETE THIS LINE)*****

        return y_pred


