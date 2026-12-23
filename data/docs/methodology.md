# Credit loss methodology (stylized)

Expected credit loss for a segment: ECL = PD x LGD x EAD.

Stressed PD under an unemployment shock of d percentage points:

    PD_stressed = 1 / (1 + exp(-(logit(PD) + beta * d)))

where beta is the segment's unemployment_beta. LGD and EAD are held fixed under stress.
