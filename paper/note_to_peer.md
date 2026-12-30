Hi! I reworked the finance part so it fits into your paper as a short stress test at the end of Section 5 (about a page plus one table), with everything else moved to an appendix.
The pitch is that it's the boundary condition for AutoGovern: governance runs on critic signals, and monthly portfolio management gives the critic basically nothing to verify, so it shows what governance does when the marginal value of self-improvement is close to zero.
I think three results carry it.
First, the critic accepted 11 of 3,155 proposals, AutoGovern's storage and freeze rules never fired, and none of the 224 testable lessons in memory had any predictive signal.
Second, per decision, refinement and memory add nothing we can tell apart from zero, and putting memory into the debate loop actually lowers returns, though that rests on 11 monthly clusters and only one of the three gaps survives dropping the canonical-order run.
Third, a pre-registered test of the Reflector found it can't tell true from false lessons from one month of absolute returns (our main outcome-bias hypothesis failed, and the section says so).
There's also a side result that might be worth checking against your own runs: with vLLM prefix caching on, identical runs diverge, and with it off they're bit-identical.
If this feels like too much for the main text, I'm happy to cut it down to an appendix with a one-line pointer from Section 5.
