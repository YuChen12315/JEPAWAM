冻 DINO ──→（轻量 img_head）──→ 可学 Q-former ──→ ϕ_t   ← Context 主可训容量
                                                      │
                         Predictor(ϕ_t, action, …) ──→ s_hat
                                                      │
未来图 ──→ 同构 EMA(Q-former) ──→ s_target ── cosine ──┘