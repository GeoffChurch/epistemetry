// Bradley-Terry with one quality factor and per-instrument terms, stated from the comparisons directly (no design
// matrix), as the reference epistemetry's NUTS Strategy over the general model is checked against (the latent-model
// spec, §10 step 3; step 3's plan, D9). It reads nothing of epistemetry: items, levels, instruments and pairs are
// indices, and the terms are written out as `epistemetry.ratings.pairwise` defines them.
//
//   eta = q[first] - q[second]                                   q = W sqrt(rho) z_eps + W sqrt(1 - rho) z_beta[level]
//       + sig_u[s] (z_u[first, s] - z_u[second, s])             an item's offset under the instrument
//       + sig_v[s] z_v[first, s]                                 order sensitivity: the item shown first
//       + orientation sig_w[s] z_w[pair]                         intransitivity, signed by the order shown
//       + sig_z[s] z_z[pair]                                     the pair's order effect
//       + alpha[s] + gamma[s] affinity                           order advantage, affinity bonus
//
// With one factor the division is rho alone (the factors' Dirichlet share is 1). Priors: W ~ Gamma(2) with mode
// `mode`, rho ~ Beta(2, 1), each per-instrument spread exponential(pc_rate), alpha and gamma N(0, bias_sd^2), every
// z standard normal.
data {
  int<lower=1> N;
  int<lower=2> T;
  int<lower=1> S;
  int<lower=2> L;
  int<lower=1> U;                                  // (item, instrument) cells
  int<lower=1> P;                                  // (pair, instrument) cells
  array[T] int<lower=1, upper=L> level;
  array[N] int<lower=1, upper=T> first;
  array[N] int<lower=1, upper=T> second;
  array[N] int<lower=1, upper=S> inst;
  array[N] int<lower=1, upper=U> cell_first;
  array[N] int<lower=1, upper=U> cell_second;
  array[N] int<lower=1, upper=P> pair;
  vector[N] orientation;
  vector[N] affinity;
  array[N] int<lower=0, upper=1> y;
  real<lower=0> pc_rate;
  real<lower=0> bias_sd;
  real<lower=0> mode;
}
parameters {
  real<lower=0> W;
  real<lower=0, upper=1> rho;
  vector<lower=0>[S] sig_u;
  vector<lower=0>[S] sig_v;
  vector<lower=0>[S] sig_w;
  vector<lower=0>[S] sig_z;
  vector[S] alpha;
  vector[S] gamma;
  vector[T] z_eps;
  vector[L] z_beta;
  vector[U] z_u;
  vector[U] z_v;
  vector[P] z_w;
  vector[P] z_z;
}
transformed parameters {
  real residual = W * sqrt(rho);
  real factor = W * sqrt(1 - rho);
  vector[T] q = residual * z_eps + factor * z_beta[level];
}
model {
  W ~ gamma(2, 1 / mode);
  rho ~ beta(2, 1);
  sig_u ~ exponential(pc_rate);
  sig_v ~ exponential(pc_rate);
  sig_w ~ exponential(pc_rate);
  sig_z ~ exponential(pc_rate);
  alpha ~ normal(0, bias_sd);
  gamma ~ normal(0, bias_sd);
  z_eps ~ std_normal();
  z_beta ~ std_normal();
  z_u ~ std_normal();
  z_v ~ std_normal();
  z_w ~ std_normal();
  z_z ~ std_normal();
  y ~ bernoulli_logit(q[first] - q[second]
                      + sig_u[inst] .* (z_u[cell_first] - z_u[cell_second])
                      + sig_v[inst] .* z_v[cell_first]
                      + orientation .* sig_w[inst] .* z_w[pair]
                      + sig_z[inst] .* z_z[pair]
                      + alpha[inst] + gamma[inst] .* affinity);
}
