# Calcul, information et physique quantique dans l'espace qang

> Index maître consolidé de l'édition française. La numérotation, les renvois et les chemins suivent l'édition de référence ; aucun résultat nouveau n'est ajouté.

**Un traité complet — index maître consolidé (édition française).**
Fusionne les deux index d'octobre 2026 (*Traité. Index maître consolidé* et *Index maître. Expérimental*)
sans écarter aucune proposition, et ajoute ce que le dépôt contient déjà et qu'aucun des deux index ne couvrait.
Base : qang 0.12.0, `RESEARCH_NOTES.md` §1–§164 et annexe A. Édition espagnole : `book/INDICE_MAESTRO_ES.md`
(même numérotation, point par point).

## Comment lire les marques

| marque | signification |
|---|---|
| **§N** | étayé : une section de `RESEARCH_NOTES.md` avec code, tests et, le cas échéant, prédictions pré-enregistrées |
| ⚠️ | présent dans le dépôt, mais l'index d'origine le disait autrement : la formulation ici est déjà corrigée |
| 🔬 | proposition de l'index d'origine sans appui dans le dépôt : à démontrer (ou à retirer) avant d'écrire le chapitre |
| 🆕 | nouvelle proposition à développer dans le livre |
| 🧪 | candidat à une mesure sur matériel réel (IQM Resonance) |

Règle générale du livre : tout ce qui est dit se produire « sur un dispositif » renvoie à des **modèles de bruit simulés**
de dispositifs IBM ou IonQ tant qu'une exécution réelle n'existe pas (partie X).

---

## PARTIE I. Fondements : la métrique angulo-probabiliste (l'unité qang)

### Chapitre 1. L'unité qang : définition, milli-qang et l'équation de probabilité ✅ écrit
1.1 Définition du qang : règle de Born p₀ = cos²(θ/2), biais polaire qg_Z = ⟨σ_z⟩ = 2p₀ − 1 = cos θ, angle qang et qg_S ; le qang comme unité d'ingénierie (analogie du décibel) — §7 ; figure : le cercle qang avec une échelle en m-qg
1.2 Théorie du milli-qang : définition et échelle (−1000 à +1000 m-qg) ; linéaire en probabilité (1 m-qg = Δp₀ = 0,0005), non linéaire en angle (1 mrad à l'équateur, 2,56° près du pôle) ; résolution par coups σ_m = 1000 sin θ/√N et N = (1000 sin θ/δ)² ; budget d'erreur de porte en m-qg ; gradient polaire ∇_qg = dm/dθ et courbure κ_qg = |d²m/dθ²| — §160, §167 ; figures : règle du milli-qang, résolution par coups, budget d'impulsion
1.3 L'équation de probabilité du qang et du milli-qang : θ, qg_Z, qg_S et m comme fonctions exactes de p₀ ; table d'ancrages ; généralisation à plusieurs résultats par la distance statistique de Wootters (angle de Bhattacharyya) — §167 ; figure : les lectures d'une même probabilité
1.3b 🆕 L'échelle angulaire qga du fondement géométrique (1000 qga par tour, distincte du m-qg qui est une lecture) : règle de Born en qga, coordonnée azimutale qg_φ, métrique de Fubini–Study et information de Fisher en qga, courbure de Berry ; trois erreurs du document source corrigées ; proposition non vérifiée sur l'énergie relativiste et l'antimatière avec sa table de noms — `tools/verify_cap01.py`
1.4 Pourquoi mesurer en qg : l'écart géométrie-probabilité (singularité du gradient et variance dépendante de l'état) — §1, §5
1.5 Inversion θ = arccos(qg_Z) et le signe de branche — §65
1.6 L'entropie du résultat qg_S, son inversibilité par moitiés et ses barres d'erreur — §2, §7, §51
1.7 L'angle qang comme transformation arcsinus d'une proportion (Bartlett, Anscombe, Freeman–Tukey) — §125
1.8 États mixtes et registres multi-qubits — §3, §4, §45
1.9 En code : `qang.probability` comme outil d'analyse (`analyze`) — §167
1.10 Portée et limites de la base : non pas une physique nouvelle mais une échelle de travail ; premier test matériel (§168, IQM Garnet) : 1,64 m-qg par porte X, erreurs d'angle de 16–55 m-qg, M2 échoué ; figure matérielle ; propositions ouvertes non vérifiées (énergie régularisée, fonction de rayonnement, plateaux stériles) — §168

### Chapitre 2. Portes natives, algèbre fermée et l'opérateur universel
2.1 La porte élémentaire RQangGate(qg_Z) et sa décomposition native en Ry(θ) — §6
2.2 🔬 L'opérateur universel U3_qang(qg_Z, φ, λ) : matrice algébrique fermée à phases découplées
2.3 🔬 Vérification de U3_qang contre les bibliothèques standard à la précision machine (I, H, X, Z)
2.4 🔬 Généralisation aux qudits (d ≥ 3) via la sous-algèbre de Cartan de su(d) et les matrices de Gell-Mann (point de départ : le test qutrit, §70–§72)
2.5 Le principe d'aire d'impulsion minimale (`qang.pulse_area`) et l'amortissement cos θ·e^(−θ²σ²/2) — §160
2.6 La porte qg signée et l'écran sans bruit pour la part de T1 que le filtre laisse passer — §68
2.7 Un ordre de qubits pour chaque SDK (Qiskit, Cirq, PennyLane, Braket, pytket) — §130
2.8 Sur la base du chapitre 1 : préparer depuis p₀ ou le m-qg ; la porte comme équation de probabilité (un nombre en m-qg fixe son action, capacité 1 − qg_S) ; aire d'impulsion en m-qg — §160, §167 ; figure : erreur en m-qg de R_x, angle demandé contre représentant d'aire minimale
2.9 🆕 Angles de porte sur l'échelle qga du chapitre 1 (X = 500 qga, H à 250 qga, R_X(324°) = R_X(900 qga), période de R_ZZ = 500 qga) ; le décalage aléatoire comme ½θ²σ²κ_qg ; propositions non vérifiées contre les plateaux — `tools/verify_cap02.py`

### Chapitre 3. Réflexions, Householder et dynamique de Grover
3.1 🔬 Matrices de rotation fermées unistochastiques et stochastiques sans fonctions transcendantes
3.2 🔬 Le réflecteur de Householder dans l'espace qang : H(qg_Z) = −qg_Z·σ_z − √(1−qg_Z²)·σ_x
3.3 🔬 Le diffuseur de Grover comme pure réflexion qg : D(qg_Z) = −H(qg_Z)
3.4 🔬 Probabilité de transition entre deux états qg : P(q1→q2) = [1 + q1q2 + √((1−q1²)(1−q2²))]/2
3.5 La trajectoire de Grover comme polynôme de Chebyshev : qg_Z(θ_k) = cos((2k+1)θ_0) — §37
3.6 Limites analytiques, angles grossiers et dépassement quand M/N n'est pas négligeable ; Grover avec bruit : la lecture qg perd contre l'histogramme — §37, §63
3.7 Estimation d'amplitude de Grover sur le simulateur bruité d'IonQ — §39
3.8 Sur la base du chapitre 1 : la probabilité de transition a un angle qang γ (l'angle entre les états) et une lecture 1000·r₁·r₂ m-qg ; la trajectoire de Grover et la résolution en profondeur en m-qg — §37, §166, §167 ; figure : trajectoire de Grover en m-qg (a = 0,1 et 0,3)
3.9 🆕 Réflexions et Grover sur l'échelle qga : composition additive en qga (pas en m-qg), arc de Fubini–Study constant par itération, drapeau de Grover en qga (pas 4t, k* = round(125/t_qga − ½)), information m²·4π²·10⁻⁶ qga⁻² ; propositions d'énergie et de rayonnement non vérifiées — `tools/verify_cap03.py`

### Chapitre 4. Statistique d'échantillonnage, inférence bayésienne et distribution de Haar
4.1 Propagation du bruit de coups par la méthode delta : Var(θ̂) ≈ 1/N — §5, §125
4.2 La distribution de Haar dans l'espace qg : théorème de la boîte à chapeau d'Archimède, qg_Z ~ U(−1, 1) — §15
4.3 L'estimateur bayésien Bêta-Binomial : intervalles exacts près des pôles là où la méthode delta s'effondre — §5, §125
4.4 Estimateurs non biaisés du second ordre pour qg² et le rayon local r² (`qg2_unbiased`) — §97, §126
4.5 ⚠️ Budget adaptatif de coups — §143 (planification des coups pour une précision qg cible). 🔬 La figure « 33,9 % de coups économisés » n'est pas dans le dépôt : la mesurer ou la retirer
4.6 Tomographie mono-qubit à peu de coups ; ombres classiques contre mesure directe — §35, §62
4.7 Fondement d'analyse fonctionnelle : Riesz–Fréchet, pourquoi qg_Z est la lecture linéaire canonique et qg_S ne l'est pas — annexe A
4.8 Sur la base du chapitre 1 : Haar est uniforme en m-qg et en p₀ (½ sin θ en angle) ; intervalles en m-qg (la méthode delta s'effondre ou sort de l'échelle) ; planification des coups en m-qg ; le milli-qang comme fonctionnelle linéaire (Riesz–Fréchet) — §15, §143, §167 ; figures : Haar en m-qg et en angle, largeurs d'intervalle à 50 coups
4.9 🆕 La phase azimutale : Var(atan2) = [1 − ½ sin²θ sin²2φ]/(N sin²θ), avec la borne de la version de travail 1/(N sin²θ) (exacte seulement sur les axes) ; l'angle qga n'est pas linéaire en ρ ; κ_qg comme explication du facteur 1,4–1,6× (non testé) et propositions ouvertes non vérifiées — `tools/verify_cap04.py`

---

## PARTIE II. Géométrie locale, optique quantique et phases géométriques

### Chapitre 5. Le rayon de Bloch local comme mesure de pureté et d'intrication ✅ écrit
5.0 L'équation de probabilité avec un rayon : p₀ = (1 + r cos θ)/2 et r² = (m_X² + m_Y² + m_Z²)/10⁶ ; à poids défini, 1 − r² = 4p₀(1 − p₀) — §167 ; figures : déficit en m-qg, direction séparée du rayon, dualité P² + V² = r²
5.1 r² = qg_X² + qg_Y² + qg_Z² = 2·Tr(ρ²) − 1 et le déficit de surface D = 1 − r² — §97
5.2 Correspondance avec le one-tangle de Coffman–Kundu–Wootters et la mesure de Meyer–Wallach — §98
5.3 Le rayon sous les portes élémentaires (rotations, CNOT, CZ, iSWAP, Fredkin) — §97
5.4 Séparer la direction polaire du rayon : θ = atan2(√(qg_X²+qg_Y²), qg_Z) = arccos(qg_Z/r) sous bruit dépolarisant — §102, §103
5.5 L'effondrement r = |qg_Z| dans les états à poids de Hamming fixe et la lecture de l'intrication dans la base Z — §98, §100, §104
5.6 Dualité onde–particule comme rayon de Bloch, et incertitude entropique avec qg_S — §127
5.7 🆕 La phase azimutale ne dépend pas du rayon sous bruit dépolarisant, déphasage et T1 (elle en dépend sous les canaux qui traitent X et Y différemment) ; l'exemple à 30° en qga ; propositions non vérifiées (pénalité de pureté, rayonnement amorti, plateaux induits par le bruit) — `tools/verify_cap05.py`

### Chapitre 6. Polarisation optique et paramètres de Stokes en unités qg
6.0 Loi de Malus comme équation de probabilité : la transmission d'un polariseur est p_0=cos ²Δ, donc l'angle qang vaut 2Δ et chaque paramètre de Stokes normalisé se lit en m-qg (S_1/S_0=qg_Z) — §167
6.0b ✅ écrit : Malus comme p₀ = cos²Δ (θ = 2Δ, m = 1000·r·a), Stokes comme valeurs qg, degré de polarisation = rayon, Mueller = règle de porte, polarimétrie à comptage de photons avec le biais de P̂ — §83, §167 ; figures : doublement d'angle, Malus en m-qg, biais du degré de polarisation
6.1 L'équivalence Poincaré–Bloch : qg_Z = S1/S0, qg_X = S2/S0, qg_Y = S3/S0 — §83
6.2 Degré de polarisation comme norme du vecteur qg, et pureté des états mixtes — §83
6.3 Matrices de Mueller sans perte et la règle qg_P′ = qg{U†PU} — §83
6.4 Loi de Malus unifiée : I(θ) = (I0/2)(1 + qg_Z cos 2θ + qg_X sin 2θ) — §83
6.5 Polarimétrie mono-photon à partir des comptes, avec intervalles crédibles — §83
6.6 🆕 L'angle sous dépolarisation (53,1° naïf → 65,2°, séparé 26,57° = 73,8 qga), complémentarité P_Z² + V² = P² et borne entropique corrigée de la pureté ; propositions polarimétriques d'énergie et de rayonnement non vérifiées — `tools/verify_cap06.py`

### Chapitre 7. Phases géométriques et théorème de Stokes sur la sphère
7.0 La phase géométrique dans l'équation de probabilité : une boucle à qg_Z constant accumule (qg_Z-1)/2=-p_1 tours, soit (m-1000)/2000 tours en milli-qang — §167
7.0b ✅ écrit : la phase d'une boucle à hauteur constante vaut p₀ tours (mod 1) ; l'interféromètre convertit la phase en cos²(γ/2) et son angle qang est la phase, avec 1/√N pour toute valeur ; octant de Pancharatnam — §84, §167 ; figures : phase contre m-qg avec trois calculs, mesure interférométrique
7.1 La connexion de Berry A = i⟨ψ|∇ψ⟩ et sa courbure comme champ de monopôle — §84
7.2 Stokes sur la sphère : γ(C) = −Ω(C)/2 comme flux de courbure — §84
7.3 Boucles à qg_Z constant : phase φ = (qg_Z − 1)/2 tours (mod 1) — §84
7.4 Trois calculs indépendants (produit de recouvrement invariant de jauge, éventail sphérique, flux numérique) — §84
7.5 La phase de Pancharatnam et l'octant canonique H → D → R → H — §84
7.6 🆕 La phase géométrique sur l'échelle qga : une boucle à hauteur constante accumule 1000·p₀ qga = (1000 + m)/2 qga (750 qga à +500 m-qg ; octant −125 qga) — `tools/verify_cap07.py`

### Chapitre 8. Information de Fisher, horloges, gravité et métrologie 🆕 (absent des deux index)
8.0 Depuis la base : l'angle qang est la coordonnée plate de Fisher (information 1 par coup) et qg_Z la coordonnée courbe (1/(1-qg_Z²)) ; la résolution en m-qg du chapitre 1 est sa borne de Cramér–Rao — §167
8.0b Géométrie de l'information en qg : information de Fisher, métrique de Fubini–Study (g_ii=1/4 dans l'ansatz réel R_Y+CZ) et le bloc des corrélateurs qg_Y ; ⚠️ le gradient naturel en coordonnées qg égale la descente euclidienne en θ : le gain de 1,3× vient de la métrique par blocs (4,6× avec la métrique complète), pas de la coordonnée — §159
8.1 Deux horloges et la gravité : la phase différentielle lue sur l'ellipse (décalage gravitationnel sur 1 m) — §126
8.2 Détection Ramsey : où opérer — §36
8.3 Métrologie GHZ : quand l'intrication bat N qubits indépendants — §58
8.4 États thermiques : qg_Z = tanh(βh) — §25
8.5 🆕 L'information de Fisher en qga (4π²·10⁻⁶ qga⁻², la Q-Fisher ; 159,15/√N qga) et le point de Schottky comme lecture et comme angle (+833,6 m-qg, 33,53° = 93,2 qga) — `tools/verify_cap08.py`

---

## PARTIE III. Physique des neutrinos, oscillations et simulation quantique (`qang.neutrino`)

### Chapitre 9. Cinématique quantique de l'oscillation de saveur dans le vide
9.0 La probabilité d'oscillation P(ν_α→ν_β) comme probabilité qang : son angle 2 arcsin √P, sa lecture m = 1000(1 − 2P) m-qg et sa barre d'erreur sur l'échelle du chapitre 1 — §167
9.1 L'oscillation ν_e ↔ ν_μ ↔ ν_τ comme rotation géométrique unitaire sur la sphère qg — §151
9.2 Probabilité dans le vide : qg_Z = cos²2θ + sin²2θ·cos Δ (loi sphérique des cosinus) et P(ν_α → ν_β) — §151
9.3 Au maximum d'oscillation l'angle de mélange est le quart de l'angle qang : θ_mix = θ_qg/4 ; pour θ > π/4 il revient à π/2 − θ (dégénérescence d'octant) — §151
9.4 Barres d'erreur indépendantes de θ : σ = 1/(4√(N+½)) — §151
9.5 Trois saveurs dans le secteur de poids 1 (|100⟩, |010⟩, |001⟩) sur 3 qubits ; PMNS comme trois portes RBS et deux phases — §151
9.6 ⚠️ Suppression du bruit avec le filtre qg : l'erreur chute d'environ 3× (3,0–3,8×) **sur des modèles de bruit simulés** — §151 ; sur matériel réel (IQM Garnet) 1,6× et le maximum d'oscillation revient à 2,6 GeV — §165 ; figures : cône de précession, spectre à trois saveurs, exécution Garnet
9.7 L'asymétrie CP dans le vide, et pourquoi elle survit même sans le filtre — §151
9.8 🆕 L'angle de mélange en qga : θ_mix = ϑ_qga/4, σ = 1,26 qga avec 1000 coups, θ ≤ 125 qga

### Chapitre 10. Effets de matière, neutrinos solaires et oscillations collectives
10.0 Probabilités de saveur dans la matière, dans le Soleil et dans les oscillations collectives lues en m-qg : les effets de matière comme décalages mesurés sur la même échelle que le bruit de coups — §167
10.1 L'effet MSW dans la Terre comme circuit de Trotter préservant le poids ; la matière imite la violation de CP — §152
10.2 Neutrinos solaires : la conversion MSW adiabatique et pourquoi tout le Soleil est une seule rotation (`solar_circuit`) — §156
10.3 Oscillations collectives : le nombre conservé est le nombre de masse, pas le nombre de saveur (`reweight_sectors`) — §154
10.4 Ordre des masses (normal contre inversé) lu à travers la matière (NUFIT_IO) — §163
10.5 🔬 Densités variables et comparaison avec le modèle solaire standard (un profil de densité réaliste ; §156 en utilise aujourd'hui un simplifié)

### Chapitre 11. Phases de Majorana, double désintégration bêta sans neutrino et neutrinos stériles
11.0 Phases de Majorana et neutrino stérile vus depuis l'équation de probabilité : ce qui ne change aucune probabilité ne change aucune lecture qang — §167
11.1 ⚠️ Les phases de Majorana sont invisibles aux oscillations : ce sont des phases diagonales que le transpileur supprime (`majorana_invisible`) ; pas une « élimination analytique » volontaire — §163
11.2 Phases de Majorana dans la masse effective m_ββ de la double désintégration bêta sans neutrino — §163
11.3 Le neutrino stérile ν_s comme quatrième qubit dans le secteur de poids 1 (`sterile_circuit`) — §163
11.4 ⚠️ Un gain de filtre de 5,5× avec 4 saveurs (3+1) **sur des modèles de bruit simulés** — §163 🧪
11.5 🔬 Limites phénoménologiques et comparaison des modèles 3+1 avec les données expérimentales à courte base
11.6 Les quatre nombres quantiques en termes qg — §155

---

## PARTIE IV. Téléportation quantique dans les réseaux optiques et distribution d'intrication (`qang.qpon`)

### Chapitre 12. Téléportation optique et la limite de la paire de Bell
12.1 Fondements de Bennett et al. (1993) et le rôle des états de Bell — §157
12.2 Canaux de fibre asymétriques avec perte : pourquoi la paire de Bell cesse d'être la ressource optimale — §157
12.3 ⚠️ La règle de conception polaire d'un réseau optique passif quantique (QPON) : **tan α* = √η / κ** (l'index d'origine disait √(η/κ)) — §157
12.4 Fidélité optimale F* = (2 + η/κ)/3 ; avec assistance F* = 1 à tan α* = √N > 1 : une ressource « plus qu'intriquée au maximum » — §157
12.5 L'état ressource optimal lu dans sa polarisation polaire : qg_Z* = cos 2α* = (κ² − η)/(κ² + η) — §157
12.6 Paires de Bell dans un réseau quantique, lues en qg — §57
12.7 🆕 La paire de Bell en qga : α = 125 qga, son qubit sur l'équateur (250 qga) — `tools/verify_qga_lecturas.py`

### Chapitre 13. Double rail, filtrage de secteur et fidélité à longue distance
13.1 Fidélité de téléportation comme lecture linéaire de trois corrélateurs qg : F = (3 + qg_XX − qg_YY + qg_ZZ)/6 — §158
13.2 Annonce des pertes par les usagers du réseau comme projecteur de filtre de secteur — §158
13.3 Encodage double rail : détecter et écarter chaque perte de photon — §158
13.4 ⚠️ À 20 km, le double rail avec le filtre bat l'optimum mono-rail sans bruit sur Torino et Fez (2 des 3 modèles simulés ; un résultat a posteriori, non pré-enregistré) — §158
13.5 🔬 Routage et commutation quantiques passifs dans les topologies métropolitaines multi-opérateurs
13.6 🆕 Répéteurs quantiques et échange d'intrication en chaîne, lus avec qg_ZZ et le filtre double rail : dans le livre, algèbre exacte (les corrélateurs des paires diagonales de Bell se multiplient ; F = (1 + w^n)/2) ; la chaîne double rail sur dispositif reste ouverte
13.7 🆕 Téléportation de porte et sa lecture dans les corrélateurs qg

---

## PARTIE V. Relativité, boucles temporelles et évaporation des trous noirs (`qang.postselection`)

> Ce sont des **modèles informationnels**, non des énoncés sur l'espace-temps (§164). Les deux sont de la téléportation
> avec post-sélection sur un résultat de Bell, c'est-à-dire un filtre sur le secteur de Bell.

### Chapitre 14. Courbes temporelles fermées post-sélectionnées (P-CTC) et résolution des paradoxes
14.1 Modélisation quantique relativiste : le formalisme D-CTC de Deutsch contre les P-CTC de Bennett–Svetlichny / Lloyd et al. (2011) — §164 (P-CTC) ; 🆕 D-CTC à développer
14.2 Téléportation dans le passé comme projection de Bell à post-sélection stricte — §164
14.3 La probabilité de succès comme pure loi trigonométrique : P_success = cos²(φ/2), dont l'angle qang arccos(2P − 1) = φ — §164
14.4 Le paradoxe du grand-père : P(paradoxe) = 0 à φ = π ; supprimé jusqu'au plancher de bruit sur Brisbane et Fez — §164
14.5 Une rotation contrôlée par un système : Tr_C(U) = diag(1, cos(φ/2)) et qg_Z(S) = (1 − c²)/(1 + c²) — §164
14.6 Effets non linéaires des P-CTC et limites de discrimination d'états non orthogonaux — 🔬 (en attente : circuit et prédiction)
14.7 🆕 La D-CTC de Deutsch comme point fixe : une comparaison numérique avec la P-CTC sur le même circuit, et ce que qg voit dans chacune : dans le livre, algèbre exacte (la P-CTC déplace m_Z de S, la D-CTC non et abaisse m_X ; le rayon local sépare les points fixes de Deutsch) ; l'exécution sur dispositif reste ouverte
14.8 🆕 Le coût de la post-sélection comme taux (cos²(φ/2)) : combien de coups coûte le « voyage temporel » sur un dispositif : dans le livre, 1/P coups par coup utile (2 à π/2, 4 à 2π/3, 400 à 0,1 rad du paradoxe ; jamais plus de 2 quand c'est contrôlé) 🧪
14.9 🆕 La loi de succès en qga, cos²(πφ_qga/1000), avec le paradoxe à 500 qga ; les erreurs polaires de 34–138 m-qg valent 41,6–84,6 qga — `tools/verify_qga_lecturas.py`

### Chapitre 15. Thermodynamique des trous noirs, chaos quantique et décodeur de Yoshida–Kitaev
15.1 Le paradoxe de perte d'information de Hawking et la complémentarité des trous noirs — §164 (contexte)
15.2 Chaos quantique et brouillage de l'information : un micro trou noir à 3 qubits avec un Clifford qui étale chaque Pauli — §164
15.3 Le protocole de Hayden–Preskill avec le décodeur de Yoshida–Kitaev : récupérer le message jeté dans l'horizon depuis le rayonnement de Hawking — §164
15.4 Formulation en unités qg et post-sélection assistée par le filtre de symétrie : succès 1/4 (m = −500), fidélité 1 sans bruit ; décoder c'est franchir l'équateur (F > 1/2 ↔ m_F > 0) ; la loi exacte P·F = 1/4 comme hyperbole (1000 + m_P)(1000 + m_F) = 10⁶, et 4PF comme diagnostic (le bruit total donne aussi un succès de 1/4) — §164 ; dans le livre, vérifié sur des Clifford et Haar
15.5 ⚠️ Fidélité récupérée 0,55–0,74 (> 1/2) **sur les modèles de bruit IBM** (Brisbane, Torino, Fez) ; sans brouillage, 0,25. L'index d'origine citait IonQ : il n'existe aucune exécution IonQ de cette expérience — §164 🧪
15.6 🆕 Trous noirs plus grands : brouilleurs à 5–7 qubits, le coût en portes et jusqu'où porte le filtre : dans le livre, exact (Haar avec un qubit rayonné donne F ≈ 4/7 ; avec 2 et 3, 0,84 et 0,95) et sur le modèle FakeFez (Clifford : 35, 126 et 252 portes ; F 0,80–0,89 mais le succès tombe à 0,105 et 4PF à 0,37) ; le brouilleur de §164 comme Clifford passe de 90 à 35 portes ; aucune exécution sur dispositif
15.7 🆕 Une courbe de Page jouet : entropie du rayonnement contre temps d'évaporation, lue avec qg_S : dans le livre, ⚠️ qg_S ne voit pas la courbe (la lecture en Z continue de monter) ; l'entropie de Rényi-2 à partir de la somme des qg_P² le fait, au coût de 4^k − 1 corrélateurs
15.8 🆕 Trous de ver traversables comme téléportation (un protocole de type ER = EPR) avec la fidélité lue dans les corrélateurs qg : dans le livre, F = (1 + qg_XX − qg_YY + qg_ZZ)/4 exact, (1, −1, 1) avec le brouilleur et (0, 0, 0) sans ; une expérience de type Jafferis 2022 reste 🔬

---

## PARTIE VI. Cybersécurité quantique, génération de nombres aléatoires et frontières post-quantiques

### Chapitre 16. Démarcation : cryptographie quantique contre cryptographie post-quantique (PQC)
16.0 ✅ écrit sur la base du chapitre 1 : le QBER de BB84 se situe au milieu de l'échelle (seuil de Shor–Preskill à 780 m-qg), l'échec de déchiffrement de ML-KEM contre le pôle (≤ 2^−138,8, à 3·10⁻³⁹ m-qg : prouvé, non mesuré) ; schéma jouet compté et exact — figures : frontière BB84/PQC, Grover, Shor par qubit
16.1 La nature de la PQC : ML-KEM (FIPS 203), ML-DSA (FIPS 204), SLH-DSA (FIPS 205) et HQC (codes, 2025) — §13, §14 (contexte)
16.2 Pourquoi qg ne s'applique pas à la PQC : pas d'opérateurs hermitiens, de qubits ni de sphère de Bloch ; la seule probabilité, δ, est comptée et ne peut pas l'être — §13, §14
16.3 Le vecteur d'attaque quantique : Grover avance l'angle qang de 4·arcsin 2^(−n/2) par itération (vérifié à 10⁻¹⁰ rad, n = 4–10) ; dans la QPE d'un état propre le registre cible reste à qg_Z = −1 et chaque qubit de comptage porte un bit en m_X ; dans Shor les lectures mono-qubit ne voient l'ordre que pour une puissance de 2 (N = 15 oui, N = 21 avec r = 6 non) — §13 ; dans le livre, état exact
16.4 Conclusion : qang est un outil de couche physique et quantique, non une cryptographie algébrique classique — §14
16.5 ⚠️ Il n'existe pas de module `qang.crypto` : la cryptographie vit dans `examples/` (bb84_*, qrng_qg_certified, ionq_sim_*) et dans `manuscript/crypto*`
16.6 🆕 Le seuil de Shor–Preskill comme angle : 0,676 rad (38,7°) = 107,6 qga — `tools/verify_qga_lecturas.py`

### Chapitre 17. Distribution quantique de clé (QKD) et BB84 dans l'espace qg
17.0 ✅ écrit sur la base du chapitre 1 : les quatre lectures BB84 donnent le centre et le demi-axe de l'image de la sphère dans chaque base ; T1 décale le centre et rétrécit d'autant, l'espion rétrécit sans le déplacer, un canal de Pauli rétrécit les axes — figures : ellipse et moniteur, clé finie, trois familles et IonQ
17.1 QBER dans les observables qg : exactement Q = (1 − r/1000)/2 avec r le demi-axe en m-qg ; (1 − |qg|)/2 est le cas symétrique — §40
17.2 Le témoin d'asymétrie A_Z = qg(0) + qg(1) = 2c_Z : relaxation instrumentale T1 ou espion (Eve) — §40
17.3 Moins de fausses alarmes sous dégradation matérielle tout en gardant la détection d'intrusion — §40, §43, §44. Chiffres réels (N = 2000) : le moniteur QBER se déclenche dans 48 % et 96 % des fenêtres avec une dérive T1 à 0,04 et 0,06, le moniteur qg dans 0,9 % et 0,6 % ; l'attaque imitant T1 passe le moniteur qg (0,6 %) par construction
17.4 Blocs finis (borne de Tomamichel–Lim–Gisin–Renner) : détection précoce de dérive sans raccourcir la clé — §43
17.5 Attaques combinées (dérive T1 avec interception active), clonage partiel, attaques sur une base et dérive T2 — §49
17.6 BB84 sur le simulateur bruité d'IonQ — §44

### Chapitre 18. Nombres aléatoires quantiques certifiés (QRNG) et audit de canal
18.0 ✅ écrit sur la base du chapitre 1 : la sortie est m_Z, la confidentialité est le rayon transverse m_⊥, et ce qu'Eve sait est une lecture de plus, m_E = √(1000² − m_⊥²) — figures : aléa privé et estimateurs, pôle et calibration, IonQ avec une fuite
18.1 Pourquoi l'analyse du biais de sortie échoue : 50/50 masque la perte d'aléa privé par décohérence (100 % des exécutions non sûres sous déphasage ou mélange thermique) — §41
18.2 Une borne d'min-entropie fermée à partir de la cohérence transverse : H_min = −log₂[(1 + √(1 − qg_X² − qg_Y²))/2] — §41
18.3 Sûreté dans 100 % des exécutions avec l'estimateur par paire ± (une rotation : 7 % non sûres à V = 0,2) contre 0 % pour l'estimateur de biais — §41
18.4 Calibration de lecture asymétrique (protocole §31) : population thermique contre erreur de détecteur ; calibrer avec la suite standard rend le certificateur non sûr (100 % des exécutions avec p ≥ 0,03) — §31, §41
18.5 QRNG sur le simulateur bruité d'IonQ (aria-1/forte-1) avec une fuite MS conçue : qg sûr dans 24 cellules sur 24, 81–90 % de la vérité — §42

### Chapitre 19. Batteries et réseaux quantiques 🆕 (absent des deux index)
19.0 ✅ écrit sur la base du chapitre 1 : énergie (1000 − m_Z)/2000, ergotropie (m_r − m_Z)/2000 et charge verrouillée par mélange (1000 − m_r)/2000 ; pour un état pur l'ergotropie vaut ω p₁ — figures : répartition et stockage, certification et registre, paire de Bell stockée
19.1 Batteries à qubits en qg : stockage (l'inversion meurt au franchissement de l'équateur, t = T1 ln 2 ; croisement fermé ln(4/3), ln(3/2)), certification (l'estimation par insertion voit une charge dans une batterie passive dans 99–100 % des exécutions) et charge verrouillée (Dicke D(4,2) : rayon local nul, somme des ergotropies locales 0) — §56
19.2 Réseaux : une paire de Bell stockée dans deux mémoires ; coupure BBM92 à 0,05–0,18 T1, un tour de DEJMPS la double presque et ne paie qu'après 0,03–0,09 T1 — §57 (partie C ; les parties A et B sont en 12.6)
19.3 🆕 Ergotropie en qga : W = ω sin²(πθ_qga/1000) — `tools/verify_qga_lecturas.py`

---

## PARTIE VII. Apprentissage automatique quantique (QML) et filtre de symétrie

### Chapitre 20. Réseaux de neurones quantiques conservant le poids (WeightQNN)
20.0 ✅ écrit sur la base du chapitre 1 : dans le secteur de poids 1 chaque qubit lit m_Z = 1000(1 − 2u_q²) ; sous T1 égal, le filtre qg donne la lecture exacte sans bruit (≤ 10⁻¹² m-qg) à un coût K = (1 − γ)^{kd} connu d'avance ; sans lui les lectures dérivent vers le pôle nord. Vérifié par le code : exactitude, loi de K, rangs de lecture (qg_Z 5 sur 10 à poids 2, qg_ZZ 10), le jumeau quadratique (9·10⁻¹⁶) et le gradient filtré dans PennyLane ; exactitudes citées des notes (pas de scikit-learn dans l'environnement). A trouvé un NaN de PennyLane 0.45.1 (default.mixed + backprop + SingleExcitation) — figures : filtre et coût, mise à l'échelle §111 et gradient
20.1 Portes RBS (Reconfigurable Beam Splitter) comme rotations de Givens conservant le poids — §76
20.2 Architectures en poids 1 (modèle E) et poids 2 (modèle W) sur 5, 6 et 8 qubits — §75, §79, §90, §111, §114
20.3 Encodage des données : normalisation unaire, produits de paires, encodage en anneau et double — §16, §87, §101
20.4 Lectures : qubit direct, tête linéaire et corrélateurs ⟨Z_iZ_j⟩ ; une lecture à deux canaux — §81, §95
20.5 Simulabilité classique et limites de l'avantage quantique — §75, §80
20.6 Le QNN multiclasse : chaque qubit une classe ; 3, 5 et 8 classes sur 8 qubits — §110, §114
20.7 QNN dans qiskit-machine-learning ; un filtre différentiable dans PennyLane — §131, §140
20.8 Activations QSP pondérées dans un KAN à une couche ; traitement du signal quantique en qg — §134, §135, §136

### Chapitre 21. Le filtre de symétrie qg et l'exactitude sous relaxation T1
21.0 ✅ écrit sur la base du chapitre 1 : le saut amène les lectures au pôle nord et l'évolution sans saut est un scalaire (1 − γ)^{k/2} sur le secteur. Vérifié par le code : le théorème dans les secteurs de poids 1 à 5 de 6 qubits (≤ 10⁻¹² m-qg), F5 (seuls les rapports des taux comptent), F6 (T1 + déphasage → déphasage seul), la règle MSE §94 contre des coups simulés (1,00–1,05) et la ZNE des lectures filtrées (45 % linéaire, 20 % Richardson) ; classification citée des notes — figures : théorème et règle, S* et ZNE
21.1 Opérateurs de Kraus de l'amortissement d'amplitude et la décroissance sans saut (1 − γ)^(k/2) — §77
21.2 Théorème : post-sélectionner le secteur de poids k restaure exactement l'état sans bruit sous T1 homogène — §77
21.3 Fraction de coups conservés : K = (1 − γ)^(k·d) ; mise à l'échelle avec qubits, poids, profondeur et coups — §94
21.4 Gradient identique : entraîner sur du bruit filtré égale entraîner sans bruit ; entraîner depuis les coups — §77, §109, §112
21.5 Propriété F5 : invariance sous dérive homogène ; dépendance uniquement des rapports (1 − γ_q)/(1 − γ_r) ; T1 inégal corrigé — §78, §82, §117
21.6 Plafond analytique et règle de décision : MSE ≈ (1 − z²)/(K·S) contre la lecture brute ; faibles fractions conservées — §96
21.7 Déphasage : le filtre plus la ZNE, à 5 et 8 qubits ; déphasage à l'intérieur des portes — §118, §122, §132, §133
21.8 Erreurs de porte et de lecture dans le simulateur de qang — §124, §129

### Chapitre 22. Calibration par écho et biais de bruit (effet de tirage)
22.0 ✅ écrit sur la base du chapitre 1 : un saut T1 amène chaque qubit au pôle nord (écarté) ; une erreur intra-secteur déplace l'excitation (mesurée par échos et inversée par M^(1/2)). Vérifié par le code : l'écho avec une erreur d'échange contrôlée (M^(1/2) retire 53–62 %, le M complet sur-corrige), F7 exact (7·10⁻¹⁵) avec 0–60 % de décisions tirées et Spearman 0,60 avec l'indice de tirage, et la lecture sans tirage (aucun basculement de décision) ; résultats de dispositif simulé cités des notes — figures : écho et tirage
22.1 Fuite intra-secteur : erreurs qui gardent le poids mais permutent l'excitation — §105
22.2 Matrices de transfert d'écho M (5×5, 10×10, 28×28) et démixage par M^(−1/2) — §105, §107, §115
22.3 Moins d'erreurs de classification sur les backends IBM et IonQ simulés — §106, §113. Figure vérifiée : l'écho réduit de 43–56 % l'erreur de valeur de décision laissée par le filtre (§106)
22.4 Le biais de bruit (effet de tirage) dans les classifieurs multiclasses : le terme K·L + (1 − K)·v_c — §121
22.5 Lectures sans tirage : robustes même sans le filtre — §123
22.6 Calibrer avec le dispositif lui-même ; tout le pipeline sur des modèles de bruit — §119, §120

### Chapitre 23. Géométrie de l'information, gradient naturel (QNG) et noyaux
23.0 ✅ écrit sur la base du chapitre 1 : optimiser dans l'angle qang, lire en qg (dE/dqg = −(1/sin θ)·dE/dθ). Vérifié par le code : descente depuis le pôle (le qg brut saute de pôle en pôle ; l'écrêtage et Tikhonov convergent plus lentement), Fisher 1 en θ et 1/(1 − qg_Z²) en qg (Monte Carlo 0,98–1,05), au moins deux évaluations par paramètre, diagonale de métrique 1/4 et blocs qg_YY exacts (1,7·10⁻¹⁶), les 20 graines QNG de §159 reproduites (103 / jamais / 79,5 / 22,5 pas), amortissement des pôles (2,3–13× à partir du taux 2), arccos(2K − 1) = 2φ et la variance du gradient (qg local 470× le global à n = 10, L = 2) ; noyaux sur dispositifs simulés cités de §161 — figures : Fisher, QNG et plateaux
23.1 La singularité dE/dqg = −(1/sin θ)·dE/dθ et ses régularisations (Tikhonov, écrêtage) — §1
23.2 Information de Fisher quantique en qg : F_Q = 1/(1 − qg_Z²) ; l'angle qang est la coordonnée plate de Fisher — §159
23.3 ⚠️ Le QNG en coordonnées qg égale la descente euclidienne en θ : le gain de 1,3× vient de la métrique par blocs qg_YY (4,6× avec la métrique complète), pas de la coordonnée — §159
23.4 Descente à pôles amortis : robustesse aux taux d'apprentissage agressifs en VQE — §9
23.5 Noyaux quantiques filtrés : réparation de la matrice de Gram 2,4–6× — §161
23.6 Plateaux stériles dans l'espace qg ; coût global contre coût qg local — §12, §23
23.7 🆕 Trois plateaux et ce que qang fait de chacun (2026-11-02) : expressivité → secteur de poids (variance sans bruit ∝ n^−2,8 à poids 1, simulable ; ∝ 1/C(n, n/2) à demi-remplissage ; exploratoire, tools/make_cap23_figures.py --sector, figure cap23_sector) ; coût global → coût qg local ; bruit T1 → filtre (gradient exact, coups de 1/K² à 1/K ; §112 T5 échoué avec K ≤ 0,14) ; l'unité ne change rien — §12, §23, §112
23.7 🆕 L'échelle qga est une coordonnée plate de Fisher (4π²·10⁻⁶ qga⁻²) ; mesurer en qga ne change pas le plateau (§12) — `tools/verify_qga_lecturas.py`

---

## PARTIE VIII. Dynamique à N corps, canaux ouverts, matière et chimie

### Chapitre 24. Simulation hamiltonienne, marches quantiques et VarQTE
24.0 ✅ écrit sur la base du chapitre 1 : conserver N transforme le poids de chaque coup en témoin et le filtre atteint chaque observable Z. Vérifié par le code : l'erreur de Trotter sans bruit et le σ² de la marche (quantique exact 1,96, Trotter 1,94, classique 0,86), les canaux comme r′ = M r + c (2,8·10⁻¹⁶), la fidélité des angles VarQTE stockés (0,934 à t = 2), la part de l'erreur que le filtre retire sur XXZ (T1 : 48,5 % avec CNOT, 99,5 % avec portes conservant N), les témoins de Gauss et de spin sans bruit, la borne de cohérence qg dans Ising (92–100 %) et les bornes RBM ; résultats de dispositif simulé lus du JSON stocké (§147, §162) ou cités (§22, §29, §60, §61, §66, §148) — figures : marche et filtres
24.1 Chaînes XY trotterisées dans le secteur de poids 1 — §147
24.2 Marches quantiques en temps continu : étalement balistique retrouvé (exposant 1,84 contre 1,94) contre diffusion pilotée par le bruit (0,87) — §147
24.3 Chaînes XXZ à plusieurs excitations : le filtre aux poids k = 1, 2, 3 — §60, §61, §148
24.4 Canaux quantiques comme applications affines de (qg_X, qg_Y, qg_Z) — §162
24.5 Évolution temporelle variationnelle (VarQTE) à profondeur fixe par le principe de McLachlan — §162
24.6 Équations différentielles — §22
24.7 Dynamique de Hubbard 1D avec filtres N et spin ; témoins de loi de Gauss dans une théorie de jauge sur réseau — §29, §66
24.8 Ising à champ transverse : l'écart d'entropie est-il un témoin de cohérence ? — §34
24.9 États RBM : le plan I–η balayé par les marginales qg — §47

### Chapitre 25. Spectroscopie quantique, PCA et chimie moléculaire
25.0 ✅ écrit sur la base du chapitre 1 : la lecture moyenne du registre compte les électrons (témoin sans référence et filtre). Vérifié par le code : le circuit PCA laisse λ_k sur le qubit k (2,2·10⁻¹⁶), H2 commute avec N, N↑ et N↓ et son ansatz atteint FCI (5·10⁻¹¹ mHa), les tests d'inversion et d'échange (3–6·10⁻¹⁶) et le mélangeur XY 100 % faisable ; résultats de dispositif simulé lus du JSON stocké (§146, §149, §153) ou cités (§21, §28, §30, §38, §50, §52–§55, §69) — figures : PCA et vérifications
25.1 PCA quantique de données dans le secteur unaire de poids 1 — §146
25.2 Rotations RBS adjacentes pour isoler les valeurs propres sur des qubits physiques — §146
25.3 Le témoin de symétrie moléculaire et le nombre d'occupation : N_e = Σ(1 − qg_Z,i)/2 — §21, §52
25.4 H2 et LiH : exactitude retrouvée sous T1 et limite des circuits profonds ; pourquoi le filtre aide H2 et pas LiH — §21, §50, §53, §54
25.5 Filtres résolus en spin (N↑, N↓), S² total et Λ (le m_l moléculaire) comme troisième filtre — §28, §55, §69, §153
25.6 Recouvrements : le test d'inversion unaire filtré contre le coût en ancilla du test d'échange — §149
25.7 Optimisation contrainte : QAOA avec « exactement K » — §30, §38

---

## PARTIE IX. Correction d'erreurs, syndromes continus et caractérisation

### Chapitre 26. Correction d'erreurs et syndromes continus
26.0 ✅ écrit sur la base du chapitre 1 : chaque syndrome est la lecture qg d'une parité. Vérifié par le code : les infidélités logiques §27 et §32 et leurs frontières (p = γ ; p = γ/4, soit T2 = T1), la règle T2/T1 et la politique du témoin qg (coût 6,4 %, 79 % correct), les formes fermées des syndromes de Leung, le code de surface d = 3 (pseudo-seuil 0,0753 ; syndromes aveugles à T1 ; décodeur T1-aware 2,1–2,5×), la sélection de coupes (§26, sans qiskit-addon-cutting) et RB/ZNE ; résultats au niveau circuit, qutrit, effacement et dispositif cités (§64, §70–§74, §88–§99) — figures : codes et découpe
26.1 Le code à 4 qubits de Leung pour les canaux dominés par T1 et le critère T2 > T1 — §27, §32
26.2 Le syndrome comme témoin qg continu : suivi de dérive et changement de code — §33, §88, §92, §93, §99
26.3 Un décodeur T1-aware sous bruit au niveau circuit ; le code de surface d = 3 en qg — §59, §64
26.4 Qutrits et qubits d'effacement : le drapeau |2⟩, la règle (1 − h) — §70, §70b, §71, §72, §73, §74
26.5 Tricotage de circuits : le multiplicateur de coups γ = 1 + 2√(1 − qg²) pour RZZ — §26
26.6 Benchmarking aléatoire et ZNE en unités qg ; qg_S comme signal de benchmarking — §10, §11

### Chapitre 27. Caractérisation matérielle en qg
27.0 ✅ écrit sur la base du chapitre 1 : la lecture d'équilibre est un thermomètre et la lecture de l'instrument est affine en qg. Vérifié par le code : le balayage avec annonce contre la calibration standard (e01 non biaisé ; température à 1 mK ; la standard voit 0), T1 contre détection de bruit unital (lecture moyenne 0,88–0,91 contre XEB/HOP 0,70–0,76 sous bruit fort ; hasard sous bruit réaliste) et les grilles de contrôle (π/2 exact ; 43 charges sur 45 meilleures avec qg) ; résultats du modèle IBM cités (§86, §145, §150) — figures : caractérisation et bruit/contrôle
27.1 T1, T2, température effective et lecture en un seul balayage — §31, §86
27.2 Quel bruit est-ce ? qg_Z moyen contre XEB/HOP — §18. Figure vérifiée : 88 % avec 100 coups et 91 % avec 1000–10 000 (bruit fort) ; sous bruit réaliste toute mesure est au hasard
27.3 Erreurs de phase conditionnelle cohérentes et diaphonie ZZ toujours active — §145, §150
27.4 Quantification du contrôle : la grille qg régulière abaisse l'erreur dans 43 distributions sur 45 (médiane 1,56×) — §17

---

## PARTIE X. Preuves expérimentales, matériel réel et audit de falsification

### Chapitre 28. Méthodologie : le protocole de falsification pré-enregistré
28.0 ✅ écrit : un audit du dépôt par le code (tools/make_cap28_figures.py). 34 exécutions stockent des verdicts : 148 prédictions, 94 réussies et 54 échouées (mis à jour le 2026-11-02 avec §170) ; les 54 prédictions épinglées par commit (§71–§165) précèdent leurs résultats ; des 16 pré-enregistrements sha256, 8 sont vérifiables dans git et 8 n'ont que leur propre horodatage. Matériel réel : IQM Garnet, neutrinos (4 sur 4, 1,59×) et milli-qang (3 sur 4, 1,64 m-qg par X) — figure : audit
28.1 La discipline du pré-enregistrement : hypothèses et prédictions validées (commit ou sha256) avant exécution — §46, §75–§164
28.2 Réussites et échecs : 94/54 sur les 34 exécutions avec verdicts stockés ; « 123 / 53 » n'est que la ligne QML (§75–§123, README). Le décompte complet de §1–§170 reste à faire à la main
28.3 Bancs d'essai : modèles de bruit calibrés d'IBM (Brisbane, Sherbrooke, Torino, Fez, une flotte de 21) et d'IonQ (Aria-1, Forte-1) — §20, §137, §144
28.4 Exécutions sur matériel réel : IonQ Forte-1 (§128) refusée avant acceptation du job ; IQM Garnet (§165, §168) donne les deux premiers points de données réels. QuTech/Quantum Inspire n'apparaît pas dans le dépôt et n'est pas utilisé
28.5 Le critère Var_θ(F_echo) n'est pas défini dans le dépôt : le chapitre le laisse de côté comme proposition non écrite
28.6 🆕 🧪 Première exécution sur matériel réel : IQM Resonance (Garnet/Emerald) — voir chapitre 31

### Chapitre 29. Les avantages empiriques confirmés (où qg apporte un bénéfice mesurable)
29.0 ✅ écrit : facteurs recalculés dispositif par dispositif à partir des exécutions stockées (tools/make_cap29_figures.py) : le filtre réduit l'erreur 1,6–11× dans 74 cas simulés, jamais pire ; 1,59× sur IQM Garnet (matériel réel) ; BB84 depuis le cache du chapitre 17 — figures : facteurs et BB84
29.1 Restauration exacte sous T1 : exactitude idéale retrouvée dans des exécutions appariées — §80. Figures vérifiées en §80 : +2,5 points à poids 1 et +16,5 à poids 2, 60 exécutions
29.2 Erreur plus faible des observables polaires sur les backends IBM et IonQ bruités simulés — §85, §144. Figures : 2,9–3,6× (§85) et 2,4–9,0× sur la flotte (§144) ; le « 2,7–3,6× » n'était pas dans les notes
29.3 Fuite intra-secteur atténuée par l'écho : décisions fausses de 15 à 3 sur 945 lectures — §106–§108 (vérifié : 15 / 7 / 3)
29.4 Quantification du contrôle (voir 27.4) — §17
29.5 Diagnostic T1 sans simulation classique (voir 27.2) — §18
29.6 Atténuation sans circuits supplémentaires : 3,4× pour les neutrinos à 3 saveurs et 5,6× avec un neutrino stérile (simulé), 1,59× sur IQM Garnet — §151, §163, §165
29.7 Cybersécurité opérationnelle : moins de fausses alarmes BB84 sous dérive thermique — §40, §43

### Chapitre 30. Limites structurelles, équivalences et résultats négatifs
30.0 ✅ écrit (tools/make_cap30_figures.py) : un état de graphe à 6 qubits identique en Z à |+⟩^6 (différence 0) ; qg_S non monotone sous T1 dans 24 circuits de volume quantique sur 24, qg_Z moyen monotone dans 21 sur 24 (les notes : 23 sur 24 avec leur modèle) ; le réseau de poids 1 est une forme quadratique (7,8·10⁻¹⁶) ; le pass de qang rejette QFT, QPE, GHZ et QV ; §157–§164 : 26 prédictions sur 45 réussies — figures : T1 et échecs
30.1 Cécité aux phases relatives et à l'intrication multipartite dans la base Z : états de graphe — §8
30.2 La non-monotonie de qg_S sous amortissement d'amplitude pur, et le correctif avec la paire (qg_S, qg_Z moyen) — §10, §14
30.3 L'équivalence QNG : aucun accélération intrinsèque par un changement de coordonnée — §159
30.4 Le filtre échoue dans les circuits profonds : LiH avec 60 portes d'intrication et Hubbard à L ≥ 4 — §29, §50
30.5 WeightQNN n'est pas une suprématie quantique face aux modèles quadratiques classiques — §75
30.6 Inapplicabilité à l'estimation de phase pure (QPE, Shor, HHL) et à la PQC — §13
30.7 Le paradoxe P-CTC sur Torino, la fidélité du décodeur et les autres échecs pré-enregistrés de §157–§164 — §157–§164
30.8 La liste consolidée des limites connues — §14
30.9 🆕 L'échelle angulaire qga donne une unité aux phases mais ne les rend pas visibles en Z

### Chapitre 31. 🆕 🧪 Première expérience sur matériel réel : IQM Resonance
31.0 ✅ écrit (tools/make_cap31_figures.py) : l'exécution §165 reconstruite depuis son fichier stocké (1,59×, maximum à 2,6 GeV contre 0,8 brut) ; 12 contre 18 portes à deux qubits vient du niveau d'optimisation (3 contre 1), pas d'IQM ; crédits 30 → 12,50 (sondes 3,3 %, exécutions 55 %) ; le module `qang.iqm` a été écrit le 2026-10-25, après les exécutions — figures : neutrinos sur Garnet et crédits
31.1 Pourquoi IQM : portes PRX et CZ natives, un réseau carré ; comment RBS et les portes XX+YY se compilent
31.2 ✅ Le module `qang.iqm` (analogue de `qang.ibm` ; écrit le 2026-10-25, après les exécutions qui utilisaient `examples/iqm_*.py` avec `qang.interop`) : erreurs de lecture depuis le profil ou les pôles, choix de chaîne, filtre qg ; répétition dans `examples/iqm_readout_chain_qg.py`
31.3 Une répétition gratuite sur les backends simulés d'IQM avant de dépenser des crédits
31.4 Budget : un job de sondage minimal (≈10 %), l'expérience principale (≈60 %), une réserve (≈30 %) ; le jeton uniquement dans une variable d'environnement
31.5 L'expérience principale pré-enregistrée : neutrinos à 3 saveurs (§151) — 3 qubits, 12 CZ (18 au niveau d'optimisation 1, sur tout ensemble natif)
31.6 Prochains candidats : P-CTC mono-qubit (§164), décodeur de Yoshida–Kitaev (§164), H2 (§20/§128)
31.7 Résultat, réussites et échecs, et comparaison avec les modèles simulés

### Chapitre 32. Architecture logicielle, écosystème multi-SDK et exécution physique
32.0 ✅ écrit (tools/make_cap32_figures.py) : l'ordre de bits Qiskit et PennyLane vérifié ; observables filtrées exactes (3,3·10⁻¹⁶, 2^(n−1) chaînes Z) ; §137, §138, §141, §142, §143 et §150 reconstruits depuis leurs fichiers stockés ; ZZ statique : le filtre retire 32–60 % de ce qui est ajouté, 3,6–5,1× sous le brut (les notes : 4–5×) — figures : méthodes et ZZ
32.1 L'ordre unifié `qang.interop` (Qiskit, Cirq, PennyLane, Braket, pytket) — §130
32.2 Primitives Qiskit V2 (SamplerV2, EstimatorV2) avec observables filtrées — §131
32.3 Compilation sectorielle sur IBM Runtime et choix de chaîne (`best_chain`) ; prédire la fraction conservée à partir de la calibration — §137, §138, §141
32.4 ⚠️ ZZ statique : `ibm.add_static_zz` **simule** la diaphonie pour mesurer ce que le filtre voit ; il ne l'atténue pas — §150
32.5 ZNE avec le filtre, et planification des coups — §142, §143
32.6 Recommandations pour le matériel supraconducteur (IBM, IQM) et à ions piégés (IonQ Cloud / AWS Braket) — §128, §137, ch. 31

## PARTIE XI. Nanoquantique 🆕

### Chapitre 33. Nanoquantique : transmission, bruit de partition et qubits à l'échelle nanométrique
⚠️ Aucun module ni section de notes de recherche pour l'instant : chaque point part de l'équation de probabilité du chapitre 1 et demande son propre développement et sa vérification.
33.0 ✅ écrit (tools/make_cap33_figures.py, ~7 s ; calcul et Monte Carlo seulement, aucune figure expérimentale) : cos(θ_T/2) = |t| à 10⁻¹⁶ ; G/G0 = N/2 + Σqg/2 et deux canaux retrouvés depuis la conductance et le bruit ; l'angle stabilise le bruit de partition (√N·σ entre 0,985 et 1,009) ; thermométrie de Coulomb : la droite d'artanh est biaisée +2,9 %, l'ajustement de Fermi non (qang perd) ; lecture de spin et budget NV en m-qg (444 000 photons pour 10 m-qg à C = 0,3) ; ODMR à la borne de Cramér–Rao — figures : QPC, bruit et Coulomb
33.1 La probabilité de transmission par effet tunnel T comme probabilité qang : θ_T = 2 arccos √T et sa lecture en m-qg
33.2 La formule de Landauer G = (2e²/h) Σ T_n : chaque canal d'un contact quantique est une lecture qang
33.3 Bruit de partition S = 2eI(1 − T) et facteur de Fano F = 1 − T : la variance binomiale T(1 − T), stabilisée par l'angle qang
33.4 Blocage de Coulomb et transistor à un électron : l'occupation d'un niveau comme p₀ et qg_Z = −tanh(x/2)
33.5 Boîtes quantiques comme qubits de charge et de spin : Rabi et lecture par capteur de charge en qg ; fidélité de lecture en m-qg
33.6 Centres NV dans le nanodiamant : le contraste ODMR comme qg_Z et la magnétométrie nanométrique en m-qg
33.7 🆕 L'étalement de l'angle en qga : 159,15/√N qga pour tout p₀ — `tools/verify_qga_lecturas.py`

## PARTIE XII. Applications transversales 🆕

### Chapitre 34. Architecture angulaire : chimie, matière condensée, optique relativiste, thermodynamique et géométrie
⚠️ Aucun module ni section de notes de recherche : il répond à une proposition de treize tests ; chacun est exécuté dans tools/make_cap34_figures.py (~25 s ; calcul exact et Monte Carlo, aucune figure expérimentale).
34.0 ✅ écrit : les « cycles qg » de la proposition sont traduits en lectures ; UCC/H₂ (FCI à 5·10⁻¹⁴, HF à +975,1 m-qg), Aharonov–Bohm (étalement constant 1/2π√N), Wigner (18,92°), Brewster, Bogoliubov (θ/2 = gd r), Jarzynski, QFI GHZ (la parité atteint N²) et Fubini–Study (K = 4, d = θ/2) tiennent ; Jordan–Wigner (−1000 m-qg dans un test de Hadamard), Hahn (F = 1 seulement statique) et Goos–Hänchen (un déplacement, 0,64 λ) sont corrigés ; Ising à 2–4 spins (pic à g/J = 0,33–0,65) et la tresse comme porte protégée échouent ; l'OTOC à 8 spins ne permet pas le test de la borne MSS — figures : Ising, Aharonov–Bohm et OTOC
34.1 Chimie quantique : Jordan–Wigner, UCC pour H₂, Larmor et l'écho de Hahn
34.2 Matière condensée : Ising transverse, chaîne de Kitaev, Aharonov–Bohm
34.3 Relativité et optique : rotation de Wigner, Fresnel et Goos–Hänchen, Bogoliubov et Unruh
34.4 Thermodynamique et métrologie : Jarzynski, information de Fisher de GHZ
34.5 Géométrie et chaos : Fubini–Study, OTOC
34.6 🆕 L'échelle qga est périodique (π = 500 qga) mais reste un angle, pas une lecture ; Ω_W = 52,6 qga ; lien avec la proposition d'énergie du chapitre 1 — `tools/verify_qga_lecturas.py`

## PARTIE XIII. Écosystème : qang dans d'autres bibliothèques 🆕

### Chapitre 35. qang comme module : modifications des bibliothèques quantiques et d'apprentissage automatique
35.0 ✅ écrit (qang 0.13.0, `qang.integrations` ; tests/test_integrations.py ; figures de tools/make_cap35_numbers.py dans trois environnements : .venv-int, .venv-dyn pour Qiskit Dynamics et WSL pour CUDA-Q) : mitiq (filtre + ZNE : 55,9 → 1,1 m-qg sous T1 et déphasage ; post_select existait déjà), qiskit-experiments (HeraldedReadout : e01 non biaisé, p et T_eff, la standard voit le qubit froid), QuTiP, Stim, scikit-learn (API complète, même exactitude 0,833 contre 0,842), JAX (grad à 2·10⁻¹⁰ ; PennyLane 0.45 exige JAX < 0.9), PyTorch, Qiskit Dynamics (exige qiskit ≤ 1.3), Qibo, pytket (demi-tours), Braket et CUDA-Q 0.16 (CPU ; le GPU exige un pilote NVIDIA plus récent) ; tableau de propositions pour chaque projet

### Chapitre 36. Architecture logicielle et écosystème multi-SDK
36.0 ✅ écrit : exigences d'import par module, installation CI et le coût d'un mauvais ordre de qubits ; `tests/test_public_api.py`

### Chapitre 37. Systèmes nanoquantiques : effet tunnel, Landauer, bruit de partition et centres NV
37.0 ✅ écrit : l'équation qang appliquée à la transmission, la conductance, le bruit de partition, l'occupation, les spins et l'ODMR

### Chapitre 38. Applications transversales lues avec qang
38.0 ✅ écrit : fermions et Jordan–Wigner, écho de Hahn, Ising, Aharonov–Bohm, Wigner, Fresnel et le vide d'Unruh

### Chapitre 39. `qang.integrations` : douze bibliothèques, un contrat de lecture
39.0 ✅ écrit : audit du code des intégrations et de leur contrat commun

### Chapitre 40. Matière et antimatière lues avec qang
40.0 ✅ écrit : conjugaison de charge, Zitterbewegung, création de paires et la paire invisible

### Chapitre 41. Voyage dans le temps lu avec qang
41.0 ✅ écrit : bilan informationnel de la post-sélection, le paradoxe du grand-père et les points fixes par l'angle

### Chapitre 42. Théorie des cordes lue avec qang
42.0 ✅ écrit : comptage exact, le niveau comme lecture en $Z$, dualité T et le rayon d'un analogue de réseau

## PARTIE XIV. Systèmes autonomes : robotique quantique et IA agentique 🆕

### Chapitre 43. Robotique quantique et contrôle autonome lus avec qang : un qubit par articulation, le budget de coups, le temps réel et Grover pour la sélection de trajectoire
43.0 ✅ écrit : budget $N=\lceil z^2\,\mathrm{tr}(JJ^{\mathsf T})/\varepsilon^2\rceil$, corrélation exacte des lectures, limite temps réel et économie de requêtes Grover ; `tools/verify_cap43.py`, `tests/test_qrobot.py`

### Chapitre 44. IA agentique quantique lue avec qang : politiques de Born, l'angle comme gradient naturel, la lecture de décision et l'allocation de coups entre outils
44.0 ✅ écrit : $I(\theta)=1$, flux $\phi_t=\phi_0+\eta\Delta t$, pôle et plancher d'exploration, décision $qg_Z$ et allocation $n_i\propto\sin\theta_i$ ; `tools/verify_cap44.py`, `tests/test_qagent.py` ; aucun `measured gain`

### Chapitre 45. Benchmark de bruit sur cinq piles : la phase qga survit à qecho et au filtrage de secteur
45.0 ✅ écrit : $\sigma=0.621699$ qga, inversion affine $250.0$ qga et MSE $1615.2\to19.4$ m-qg² ($83.39\times$) ; `tools/verify_exp_f13.py` ; aucun QPU

### Chapitre 46. Audit métrologique : compatibilité et anatomie des métriques
46.0 ✅ écrit : matrice de compatibilité et anatomie des métriques, addendum du bloc B3 ; `tools/verify_exp_a.py`

## PARTIE XV. Mesure, bruit et protocoles d'entraînement en qga 🆕

### Chapitre 47. Lectures auditables : comptes, estimateurs et covariances
47.0 ✅ écrit : pré-enregistrement à cinq champs, `canonical_counts`, `analyze`, `qg_estimate`, covariances et rayon/direction dans trois bases ; `tools/verify_cap47.py`

### Chapitre 48. Amplitudes et phase azimutale : ce qu'une lecture en $Z$ ne peut pas estimer
48.0 ✅ écrit : phase polaire, azimutale et conique séparées ; attribuer un azimut à un échantillon réel reste `unverified` sans $X$ et $Y$

### Chapitre 49. Filtre de symétrie et budget de coups : exposition, écho et démixage
49.0 ✅ écrit : filtre, repondération, exposition de secteur, matrice d'écho et sac à dos de stabilisateurs vérifiés par force brute ; `tools/verify_cap49.py` ; aucun pré-enregistrement ni matériel

### Chapitre 50. Plateaux stériles et limites d'entraînement : jacobien, Fisher et bornes de coups
50.0 ✅ écrit : diagnostic de plateau et bornes de coups `exact` ; extrapolation matérielle `unverified`

### Chapitre 51. Bayes non-IID, estimateurs non linéaires, géométrie de secteur et concentration
51.0 écrit : huit sous-mesures implémentées ; `book/fr/qjax51.qmd`, `tools/verify_cap51.py`

### Chapitre 52. Allocation d'atténuation, appariement de courbure, fuite hétérogène et audit métrologique
52.0 écrit : huit sous-mesures implémentées ; `book/fr/qjax52.qmd`, `tools/verify_cap52.py`

### Chapitre 53. Neutrinos collectifs, chimie au-delà de PySCF, métrologie non markovienne et démarcation relativiste
53.0 écrit : esquisses de fronts et trois modules de front négatif ; `book/fr/qjax53.qmd`

### Chapitre 54. Retour robotique, bandits quantiques, mélangeurs de secteur et détection de points de changement
54.0 écrit : esquisses de fronts sans résultats mesurés ; `book/fr/qjax54.qmd`

### Chapitre 55. Bioexcitons, radicaux, atmosphère, double flux, géophysique, gravitation, polarimétrie, liaisons spatiales, brouillage et neutrinos UHE
55.0 écrit : esquisses de fronts sans résultats mesurés ; `book/fr/qjax55.qmd`

### Chapitre 56. Registre v0.18 : 26 fronts pré-enregistrés, huit sous-mesures implémentées
56.0 écrit : `load_ledger(book,7,52)`, 26 charges utiles et digest gelé ; `book/fr/qjax56.qmd`, `tools/verify_cap56.py`

### Chapitre 57. Registre v0.19 : 26 charges utiles dirigées et vérification reproductible
57.0 écrit : 26 charges utiles avec `direction`, 12 artéfacts et v018 gelé ; `book/fr/qjax57.qmd`, `tools/verify_cap57.py`

### Chapitre 58. Vingt fronts analytiques avec assistants auditables
58.0 écrit : `qv019_fronts.FRONT_FUNCS` et réutilisation des modules v018 ; `book/fr/qjax58.qmd`

### Chapitre 59. Fronts négatifs, version 0.19.0 et fermeture des portes
59.0 écrit : T12, T20, T24 et T26 sans gain ; `book/fr/qjax59.qmd`, `tools/verify_cap57.py`

---


### Chapitre 60. Métrologie Ramsey/NISQ à contraste polaire
60.0 écrit : estimateur polaire conscient contre naïf en qga, MSE/biais sous dépolarisation ; `book/fr/qjax60.qmd`, `tools/verify_cap60.py`

### Chapitre 61. Audit binaire pré-enregistré et comptes en mqg
61.0 écrit : FPR exact, détection de dérive, couverture Wilson contre normale ; `book/fr/qjax61.qmd`, `tools/verify_cap61.py`

### Chapitre 62. Polarimétrie double rail avec pertes et lecture de Stokes
62.0 écrit : filtre de secteur contre non filtré, inversion consciente de la dépolarisation, couverture des IC ; `book/fr/qjax62.qmd`, `tools/verify_cap62.py`


### Chapitre 63. Lecture affine, secteur et point sans traînée (v021)
63.0 écrit : correction affine, filtre de secteur, point sans traînée ; `book/fr/qjax63.qmd`, `tools/verify_cap63.py`

### Chapitre 64. QBER de QKD, clé conservatrice et couverture (v021)
64.0 écrit : écrêtage physique, décision conservatrice, couverture de Wilson, alarme ; `book/fr/qjax64.qmd`, `tools/verify_cap64.py`

### Chapitre 65. Entropie QRNG, dérive et extracteur (v021)
65.0 écrit : entropie certifiée, dérive par blocs, Toeplitz, CHSH ; `book/fr/qjax65.qmd`, `tools/verify_cap65.py`

### Chapitre 66. Fisher en chimie : coordonnée qg contre θ (v022)
66.0 écrit : rapport 4/3, filtre de fuite N=3, contrôle N=2 ; `book/fr/qjax66.qmd`, `tools/verify_cap66.py`

### Chapitre 67. VQE sous T1 : biais d'énergie et filtre de secteur (v022)
67.0 écrit : dimère de Hubbard, secteur N=2, gain 0,120517 Ha ; `book/fr/qjax67.qmd`, `tools/verify_cap67.py`

### Chapitre 68. Calibration de noyau : réparation de Gram (v022)
68.0 écrit : comptes catégoriels, Gram brut contre filtré-normalisé ; `book/fr/qjax68.qmd`, `tools/verify_cap68.py`

### Chapitre 69. Plateau stérile : qg contre rapport de variance global (v022)
69.0 écrit : n=8, L=2, rapport 40,917, contrôle n=4 ; `book/fr/qjax69.qmd`, `tools/verify_cap69.py`

### Chapitre 70. Masque spectral avant Born contre troncature Walsh (v023, F01)
70.0 écrit : contraste pré-enregistré avec qang et sans qang ; `book/fr/qjax70.qmd`, `tools/verify_cap70.py`
70.1 écrit : distribution à bande limitée sur 4 qubits et 5 coefficients conservés ; `qang.qspectral`
70.2 écrit : TV 0,133980 avec qang contre 0,208468 sans qang, gain 0,074489
70.3 écrit : ablation n=2 et gain de contrôle 0,037072
70.4 écrit : preuve simulée, aucune mesure matérielle

### Chapitre 71. Codage Fourier contre qg à haute fréquence (v023, F02)
71.0 écrit : contraste pré-enregistré entre Fourier classique et codage qg ; `book/fr/qjax71.qmd`, `tools/verify_cap71.py`
71.1 écrit : cible cos(8 pi x), base cosinus et base Chebyshev à 9 fonctions ; `qang.qspectral`
71.2 écrit : MSE 0,456257 avec qang contre 0,000000 sans qang ; gain Fourier 0,456257
71.3 écrit : contrôle cos(2 pi x) avec gain 0,000184 ; proxies `moment_ratio` et `tail_exponent`
71.4 écrit : preuve simulée ; le codage qg perd en haute fréquence

### Chapitre 72. Biais de lecture contre biais de troncature (v023, F03)
72.0 écrit : contraste pré-enregistré entre inversion de lecture et troncature Walsh ; `book/fr/qjax72.qmd`, `tools/verify_cap72.py`
72.1 écrit : canal affine asymétrique e01=0,03, e10=0,01, N=4096 et N_cal=65536 ; `qang.qecho`
72.2 écrit : MSE 184,276104 avec qang contre 2104,667969 sans qang, gain 1920,391865
72.3 écrit : TV 0,003000 après inversion ; contrôle symétrique gain 1272,702026
72.4 écrit : preuve simulée ; aucun gain matériel rapporté

### Chapitre 73. Compilation consciente du bruit : décroissance, diaphonie et lecture en Rydberg et ions piégés
73.0 écrit : contraste « sans qang vs avec qang » pour décroissance, ZZ always-on, blocage Rydberg et lecture ions piégés ; `book/fr/qjax73.qmd`, `tools/verify_cap73.py`
73.1 écrit : lecture affine $m_{raw}=k m+1000(e10-e01)$, inversion, décroissance/déphasage et pénalité ZZ $2\pi\nu t$ ; `qang.qcompile`
73.2 écrit : Rydberg avec blocage dur $r<R_b$, $e_{gr},e_{rg},p_{loss}$ ; ions avec $e_{bd},e_{db}$, $\chi_{ij}$ et chauffage optionnel
73.3 écrit : table de vérification avec $qg_Z$, $m\text{-}qg$, $qga$ et sélection naive vs qang
73.4 écrit : preuve simulée/déterministe ; aucun gain matériel mesuré

---

## Appendices
A. Catalogue des 15 portes fondamentales en représentation qg ; angles de porte en qga (R_X(500 qga) = X à une phase près)
B. Formules de transition, matrices de Gell-Mann 🔬 et polynômes de Chebyshev dans les circuits paramétriques — §37 ; état et biais avec l'angle en qga
C. Le protocole de calibration par écho et l'inversion matricielle dans les secteurs de Hamming — §105–§108
D. Référence rapide de l'API qang 0.12.0 : core, formulation, sectors, qml, ibm, interop, pulse_area, neutrino, postselection, qpon, fisher, kernels, varqte, channels, angular, qsp, knitting, qec, statistics, polarization, geometric, clock_comparison, complementarity, proportions (⚠️ pas de `crypto` ; ⚠️ `iqm` pas encore écrit, voir 31.2)
E. Déclaration de falsification et registre des prédictions pré-enregistrées (décompte complet §1–§164)
F. Fondement d'analyse fonctionnelle : Riesz–Fréchet — annexe A des notes
G. Énergie relativiste et antimatière comme lectures qang : l'angle relativiste (cos θ_r = 1/γ) en qga ; ⟨β⟩ = mc²/E comme qg_Z (p₁ = T/2E, m = 1000/γ m-qg) ; la branche négative et la conjugaison de charge, qui inverse la lecture ; le qubit de Pythagore (p₀ = 1/γ², angle double) ; le bruit de coups de l'angle — `tools/verify_apendice_g.py`
H. Catalogue des sous-mesures qang — `book/fr/appendice_h.qmd`
I. Registre de pré-enregistrement v0.18 — `book/fr/appendice_i.qmd`
J. Registre de pré-enregistrement v0.19 — `book/fr/appendice_j.qmd`
K. Registre de pré-enregistrement v0.20 — `book/fr/appendice_k.qmd`
L. Pré-enregistrement v021 (chapitres 63-65) — `book/fr/appendice_l.qmd`
M. Pré-enregistrement v022 (chapitres 66-69) — `book/fr/appendice_m.qmd`

Bibliographie générale et registre DOI de Zenodo (10.5281/zenodo.22832150 et préprints associés).

---

## Domaines en évaluation (sans `measured_gain`) ??

- **FLUIDES (F1-F4) :** crochets vérifiés `qang.integrations.jax.transition_matrix` (:156), `transition_probability` (:176), `qg_from_p0` (:54), `filtered_qg_z` (:79), `block_weight_variance` (`qang/qstring.py:234`), `luttinger_k_from_variance` (:243), `information_curvature` (`qang/integrations/jax.py:127`), `dissipative_deficit` (:132), `amplitude_damping` (`qang/channels.py:43`), `phase_damping` (:47), `thermal_relaxation` (:55), `solid_angle` (`qang/geometric.py:71`), `berry_phase_from_solid_angle` (:83), `geometric_phase_qg` (:105). Statut : ni jeu de données ni référence ; non compté comme couverture mesurée.
- **SCIENCES DE LA TERRE (E1-E3) :** E1 `qang.clock_comparison.redshift_phase` (:53), `ellipse_estimate` (:73), `moment_estimate` (:97), `simulate_pairs` (:109) ; E2 `qang.proportions.theta_from_proportion` (:61), `proportion_interval` (:109), `cohens_h` (:127), `compare_proportions` (:132) ; E3 aucune API de domaine vérifiée (analogues F2/F4). Écarté : « Terre » dans `book/es/qjax13.qmd:1,13,17` est du MSW de neutrinos, pas de la géoscience.
- **NATURE (N1-N4, biologique/écologique) :** N1 `WeightQNNClassifier` (`qang/integrations/sklearn.py:43`), `MultiClassQNNClassifier` (:78), `WeightQNNTorch` (`qang/integrations/torch.py:41`), données `examples/qnn_classifier_qg.py:12-19` ; N2 `renyi2_subsystem` (`qang/qscramble.py:87`), `qg_S_mean` (:93), `von_neumann_entropy_bits` (`qang/complementarity.py:63`), `entropic_sum` (:70) ; N3 `transition_matrix` (:156), `transition_probability` (:176), `chebyshev_trajectory` (:182) ; N4 `dissipative_deficit` (:132), `phase_damping` (`qang/channels.py:47`), `geometric_phase_qg` (:105). Écarté : « nature/natural gradient » ou des citations à *Nature* ne comptent pas comme domaine naturel.
- **P1 (pont QRNG→PQC, périphérique) :** `toeplitz_extract` (`qang/qrng.py:65`), `bell_chsh` (:76), `proportion_interval` (`qang/proportions.py:109`), `shots_to_resolve_bias` (`qang/qdemarc.py:57`). Conditionné par `pqc_out_of_scope = against` ; ne rouvre pas le domaine PQC.

## Points ouverts avant rédaction

**À démontrer ou à retirer (🔬) :** l'analogie du décibel (1.6) ; U3_qang et sa vérification (2.2–2.3) ; les qudits avec Gell-Mann
(2.4) ; Householder, Grover comme réflexion et la formule de transition (3.1–3.4) ; le chiffre de 33,9 % (4.5) ; le modèle
solaire standard (10.5) ; la phénoménologie 3+1 (11.5) ; le routage métropolitain (13.5) ; les P-CTC non linéaires (14.6) ; Quantum
Inspire (28.4, hors du dépôt) ; Var_θ(F_echo) (28.5, non défini) ; le décompte complet à la main (28.2).

**Propositions nouvelles (🆕) :** horloges et métrologie (ch. 8) ; répéteurs et téléportation de porte (13.6–13.7) ;
D-CTC (14.7) et le coût de la post-sélection (14.8) ; trous noirs plus grands, courbe de Page et trous de ver traversables
(15.6–15.8) ; batteries (ch. 19).
