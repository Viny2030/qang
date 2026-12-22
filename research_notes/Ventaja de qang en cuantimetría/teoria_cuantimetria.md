# Teoría de la ventaja cuántica en cuantimetría (consulta: 2026-12-20)

> Nota de alcance: distingo (i) *ventaja absoluta* (menor $\Delta\theta$ a iguales recursos), (ii) *ventaja de escalado* (exponente de $N$), y (iii) *ventaja normalizada por recursos totales*. Un mejor exponente no implica menor error absoluto a $N$ pequeño ni menor coste total.

## 1. Cota de Cramér-Rao, QFI y SQL frente a Heisenberg

### Takeaway
Para $m$ repeticiones independientes, $\operatorname{Var}(\hat\theta)\ge [mF_Q(\theta)]^{-1}$, con $F_Q=\operatorname{Tr}[\rho_\theta L_\theta^2]$ y $\partial_\theta\rho_\theta=(\rho_\theta L_\theta+L_\theta\rho_\theta)/2$. Bajo generación unitaria lineal $U_\theta=e^{-i\theta G}$ con $G=\sum_{i=1}^N g_i$, estados separables dan $F_Q\le N(\lambda_{\max}-\lambda_{\min})^2$ (SQL, $\Delta\theta\sim N^{-1/2}$) y GHZ da $F_Q=N^2(\lambda_{\max}-\lambda_{\min})^2$ (Heisenberg, $\Delta\theta\sim N^{-1}$).

### Cited Findings
- La QFI es la métrica de la familia $\rho_\theta$; la cota cuántica de Cramér-Rao y su saturabilidad asintótica son el marco estándar de la cuantimetría, con mejora típica $\sqrt{n}$ y óptimo cuántico $n$ bajo recursos adecuados — [Giovannetti, Lloyd & Maccone, *Quantum metrology*, PRL 96, 010401 (2006)](https://arxiv.org/abs/quant-ph/0509179); [revisión Nature Photonics 5, 222 (2011)](https://arxiv.org/abs/1102.2318).
- La revisión canónica establece explícitamente el contraste $n^{-1/2}$ (estimación clásica por promediado) frente a $1/n$ (efectos cuánticos como entrelazamiento) — [Giovannetti et al., *Advances in Quantum Metrology* (2011)](https://arxiv.org/abs/1102.2318).
- En interferometría óptica, pérdida, difusión de fase y visibilidad imperfecta cambian las cotas fundamentales; la cota ideal de Heisenberg no sobrevive automáticamente — [Demkowicz-Dobrzanski, Jarzyna & Kolodynski, *Quantum limits in optical interferometry*, Progress in Optics 60, 345 (2015)](https://arxiv.org/abs/1405.7703).
- Para $N$ consultas al mismo generador, la cota de "resource count" $C=\sum_k\langle |G_k|\rangle$ restaura una forma de Heisenberg $F_Q\propto C^2$; aparentes escalados "super-Heisenberg" colapsan al contar correctamente energía/consultas — [Wang et al., *Resource Count Restores the Heisenberg Limit in Quantum Metrology* (2026)](https://arxiv.org/abs/2612.01666).
- La cota de Heisenberg convencional derivada de QFI no es saturable con información previa finita: para $n$ aplicaciones aparece $\Delta\varphi\ge \pi/[n(\lambda_+-\lambda_-)]$ — [Gorecki et al., *$\pi$-Corrected Heisenberg Limit*, PRL 124, 030501 (2020)](https://arxiv.org/abs/1907.05428).

### Inferences
- Si se reporta $\Delta\omega\propto N^{-\alpha}$ con $\alpha>1$, verificar primero la definición de $N$ ( fotones, átomos, consultas, tiempo, energía). La literatura reciente muestra que escalados aparentemente super-Heisenberg suelen deberse a recursos mal contabilizados — [Wang et al. (2026)](https://arxiv.org/abs/2612.01666).
- SQL y Heisenberg son enunciados asintóticos locales; $F_Q$ es una cota inferior (CRB), no una garantía de que un estimador finito la alcance — [Giovannetti et al. (2006)](https://arxiv.org/abs/quant-ph/0509179); [Sugiyama, *Precision-Guaranteed Quantum Metrology*, PRA 91, 042126 (2015)](https://arxiv.org/abs/1407.8065).

### Gaps
- No se encontró en esta revisión una fórmula única y universal de "resource-normalized advantage" aplicable a todos los platforms; el criterio debe declararse caso por caso.

## 2. Ramsey bajo desfase de Markov: tiempo óptimo y GHZ frente a producto

### Takeaway
Bajo desfase independiente de Markov con $T_2$ por qubit y modelo $\mathcal{L}=\omega\sum_i \sigma_z^{(i)}/2+\sum_i(1/T_2)\mathcal{D}[\sigma_z^{(i)}]$, se tiene $F_Q^{\rm GHZ}(T)=n^2T^2e^{-2nT/T_2}$ y $F_Q^{\rm prod}(T)=nT^2e^{-2T/T_2}$. Los tiempos $T_{\rm GHZ}=T_2/(2n)$ y $T_{\rm prod}=T_2/2$ maximizan $F_Q/T$ (información por unidad de tiempo; `qang.qmetro.optimal_T`), con máximo común $(F_Q/T)_{\max}=nT_2/(2e)$; si se maximiza $F_Q$ directamente, los óptimos son $T_2/n$ y $T_2$ con máximos $T_2^2/e^2$ y $nT_2^2/e^2$. Por tanto **ambos escalan linealmente en $n$**; no hay ventaja Heisenberg asintótica bajo este modelo.

### Cited Findings
- Huelga et al. mostraron que, con desfase independiente, Ramsey sobre átomos no correlacionados y medición óptima sobre estados maximalmente entrelazados dan la misma resolución asintótica; estados parcialmente entrelazados pueden ser óptimos — [Huelga et al., *On the Improvement of Frequency Standards with Quantum Entanglement*, PRL 79, 3865 (1997)](https://arxiv.org/abs/quant-ph/9707014).
- Bajo descoherencia, el máximo realzante cuántico es genéricamente un factor constante, no una mejora cuadrática; se derivan cotas para desfase, depolarización, emisión espontánea y pérdida de fotones — [Demkowicz-Dobrzanski, Kolodynski & Guta, *The elusive Heisenberg limit in quantum enhanced metrology*, Nature Communications 3, 1063 (2012)](https://arxiv.org/abs/1201.3940).
- El enfoque bayesiano muestra que tiempo óptimo de interrogación y conocimiento previo compiten; la QFI aparece en la coste bayesiano promedio bajo ruido gaussiano — [Macieszczak, Fraas & Demkowicz-Dobrzanski, *Bayesian quantum frequency estimation in presence of collective dephasing*, New J. Phys. 16, 113002 (2014)](https://arxiv.org/abs/1311.5576).
- En ruido de Markov general con parámetro en la parte hamiltoniana, una condición algebraica simple implica escala máxima $1/\sqrt{T}$ mesmo con estrategias adaptativas; para recuperar $1/T$ se requiere una estructura tipo QEC — [Demkowicz-Dobrzanski, Czajkowski & Sekatski, *Adaptive quantum metrology under general Markovian noise*, PRX 7, 041009 (2017)](https://arxiv.org/abs/1704.06280).

### Inferences
- Derivación interna (coherente con el modelo de Huelga 1997): $\partial_T(F/T)=n^2e^{-2nT/T_2}(1-2nT/T_2)=0\Rightarrow T=T_2/(2n)$; para producto, $\partial_T(F/T)=ne^{-2T/T_2}(1-2T/T_2)=0\Rightarrow T=T_2/2$. Sustituyendo: $(F_{\rm GHZ}/T)_{\max}=n^2(T_2/2n)e^{-1}=nT_2/(2e)$ y $(F_{\rm prod}/T)_{\max}=n(T_2/2)e^{-1}=nT_2/(2e)$. Si en cambio se deriva $F$: $\partial_T F=n^2Te^{-2nT/T_2}(2-2nT/T_2)=0\Rightarrow T=T_2/n$ y $\partial_T F=nTe^{-2T/T_2}(2-2T/T_2)=0\Rightarrow T=T_2$, con $F_{\rm GHZ}^{\max}=T_2^2/e^2$ y $F_{\rm prod}^{\max}=nT_2^2/e^2$. Por tanto, **la afirmación del usuario de factor $n^2$ vs $n$ con esos mismos óptimos es internamente inconsistente**: el factor de decaimiento $e^{-2nT/T_2}$ anula la ganancia cuadrática al optimizar $T$.
- Si el desfase es colectivo (ruido común) o correlacionado, pueden existir subespacios libres de decoherencia y escalado Heisenberg robusto — [Jeske, Cole & Huelga, *Quantum metrology in the presence of spatially correlated noise: Restoring Heisenberg scaling*, New J. Phys. 16, 073039 (2014)](https://arxiv.org/abs/1307.6301).
- La comparación justa debe fijar $T$, número de shot y tasa de repetición; al fijar $T$ pequeño, GHZ puede dar ventaja absoluta temporal, pero al optimizar cada estrategia por separado la ventaja asintótica desaparece bajo ruido local de Markov.

### Gaps
- No se recuperó el texto completo de Huelga 1997 para reproducir literalmente sus constantes; la derivación anterior es del modelo estándar y debe verificarse contra el apéndice del paper antes de usar cifras exactas en el libro.

## 3. Pérdida, eficiencia, ruido correlacionado, $1/f$ y corrección de errores

### Takeaway
Pérdida y detección imperfecta degradan la QFI y, sin control global o QEC, reducen la ventaja a un factor constante. Ruido correlacionado espacial/temporalmente puede restaurar escalado Heidelberg en subespacios protegidos; el ruido $1/f$ (no Markoviano) requiere control dinámico/QEC/adaptación. QEC recupera Heisenberg **solo si** se cumplen condiciones de compatibilidad señal–ruido y se dispone de recursos y control suficientes.

### Cited Findings
- Pérdida y visibilidad imperfecta imponen cotas fundamentalmente distintas a la ideales en interferometría óptica — [Demkowicz-Dobrzanski et al. (2015)](https://arxiv.org/abs/1405.7703).
- Con mediciones ruidosas, control global permite recuperar Heisenberg asintóticamente; control local limita la ventaja a factor constante — [Len et al., *Quantum metrology with imperfect measurements*, Nature Communications 13, 6971 (2022)](https://arxiv.org/abs/2109.01160).
- Ruido de desfase local y Markoviano hace equivalentes productos y estados maximamente entrelazados; correlaciones espaciales finitas permiten estados entrelazados robustos con escalado Heisenberg persistente — [Jeske et al. (2014)](https://arxiv.org/abs/1307.6301).
- Cotas universales para ruido correlacionado temporal/espacial muestran: desfase paralelo a la señal no da Heisenberg, desfase perpendicular sí puede darlo; correlaciones negativas pueden ayudar — [Kurdzialek, Albarelli & Demkowicz-Dobrzanski, *Universal bounds for quantum metrology in the presence of correlated noise*, PRL 135, 130801 (2025)](https://arxiv.org/abs/2410.01881).
- Ruido fluctuante desconocido (típico en deriva tipo $1/f$) genera sesgo sistemático que puede anular la ventaja; mitigación por purificación virtual puede recuperar escalado superclásico en casos concretos — [Yamamoto et al., *Error-Mitigated Quantum Metrology via Virtual Purification*, PRL 129, 250503 (2022)](https://arxiv.org/abs/2112.01850).
- QEC permite Heisenberg bajo ruido de Markov si se cumple condición necesaria y suficiente, con ancillas sin ruido y procesamiento rápido y preciso — [Zhou, Zhang, Preskill & Jiang, *Achieving the Heisenberg limit in quantum metrology using quantum error correction*, Nature Communications 9, 78 (2018)](https://arxiv.org/abs/1706.02445).
- Bajo controles restringidos (sin QEC), el HL puede ser inalcanzable; se determina condición necesaria y suficiente para SQL y se prueba un suelo de error en otros casos — [Zhou, *Limits of noisy quantum metrology with restricted quantum controls*, PRL 133, 170801 (2024)](https://arxiv.org/abs/2402.18765).
- QEC fault-tolerant con errores también en preparación y medición muestra umbral por debajo del cual se recupera HL — [Sahu, Xu & Zhou, *Achieving the Heisenberg limit using fault-tolerant quantum error correction* (2026)](https://arxiv.org/abs/2601.05457).
- La preparación de estados many-body tiene un coste temporal ligado a Lieb-Robinson que restringe el HL efectivo — [Chu, Li & Cai, *Strong quantum metrological limit from many-body physics*, PRL 130, 170801 (2023)](https://arxiv.org/abs/2301.12113).

### Inferences
- No basta con "usar entrelazamiento": debe demostrarse que el ruido no actúa como generador de señal irremediablemente indistinguible. La condición HNLS (Hamiltonian-not-in-Lindblad-span) y sus extensiones son el filtro teórico — [Demkowicz-Dobrzanski et al. (2017)](https://arxiv.org/abs/1704.06280); [Zhou et al. (2018)](https://arxiv.org/abs/1706.02445).
- QEC no es automáticamente gratis: ancillas, síndromes, tasa de corrección y fidelidad de compuertas deben incluirse en el presupuesto de recursos. QEC con corrección infinitamente rápida es idealización; corrección discreta tiene límites prácticos — [Shettell et al., *Practical Limits of Error Correction for Quantum Metrology*, New J. Phys. (2021)](https://arxiv.org/abs/2101.02823).
- Para $1/f$ no se encontró una revisión dedicada con el término exacto en los buscadores usados;la evidencia disponible es indirecta vía ruido no Markoviano/correlacionado y mitigación de fluctuaciones.

### Gaps
- Falta una referencia canónica 2023-2026 que cuantifique explicitamente escalado bajo $1/f$ en Ramsey con GHZ; no se debe afirmar un exponente sin modelo de espectro y cortes UV/IR.

## 4. Evidencia mínima antes de reclamar ventaja cuántica

### Takeaway
La evidencia mínima es: línea base clásica/es separable con los mismos recursos totales, estimador y cota aplicados, calendario de shots/tiempo, calibración, modelo de ruido medido, y análisis de sesgo + incertidumbre (no solo CRB asintótico).

### Cited Findings
- La CRB es asintótica; con datos finitos se requieren métodos que garanticen precisión (cotas superiores de error) — [Sugiyama (2015)](https://arxiv.org/abs/1407.8065).
- El marco bayesiano no-asintótico fue desarrollado precisamente porque el número de accesos siempre es finito y el conocimiento previo moderado; muestra efecto de prior, correlaciones y datos limitados — [Rubio, *Non-asymptotic quantum metrology* (tesis, 2020)](https://arxiv.org/abs/1912.02324).
- La ventaja de escalado many-body debe incluir tiempo de preparación del recurso — [Chu et al. (2023)](https://arxiv.org/abs/2301.12113).
- En postselección, la precisión aparente debe normalizarse por probabilidad de éxito/coste de medición; existe literatura específica sobre límites y coste — [Arvidsson-Shukur et al., *Quantum Advantage in Postselected Metrology*, Nature Communications 11, 3775 (2020)](https://arxiv.org/abs/1903.02563); [Das et al., *Bounding Quantum Advantages in Postselected Metrology*, PRA 107, 042413 (2023)](https://arxiv.org/abs/2108.09220).
- Un Diseño extremo a extremo reciente enfatiza que "ventaja cuántica + resiliencia al ruido" exige analizar sensibilidad teórica, factibilidad y robustez simultáneamente — [Loughlin et al., *Noise-Resilient Quantum Metrology* (2025/2026)](https://arxiv.org/abs/2509.25384).

### Inferences
- Check-list operativo para `qang`/`qg`: (1) fijar $\theta$ y rango/localidad; (2) declarar $N_{\rm atom}$, $N_{\rm shot}$, $T$, ancho de banda y energía; (3) comparar contra COGES/split-sensible clásico óptimo con mismo presupuesto; (4) usar CRB con $m$ shots y,QFI de canal ruidoso; (5) medir $T_2$, $T_1$, pérdida, eficiencia y deriva; (6) optimizar $T$ por separado en cada estrategia; (7) estimar sesgo con calibración/inversión de signos; (8)reportar intervalos, seed y backend; (9) separar simulación ideal, ruidosa y hardware; (10) no llamar "Heisenberg" a un factor constante.

### Gaps
- No se encontró una norma experimental universal (tipo "CONSORT") para declarar ventaja en cuantimetría; el check-list es síntesis de buenas prácticas de las fuentes citadas.

## 5. Referencias clave (URL y relevancia, acceso 2026-12-20)

- [Giovannetti, Lloyd & Maccone, *Quantum metrology*, PRL 96, 010401 (2006)](https://arxiv.org/abs/quant-ph/0509179) — marco fundacional y optimalidad $1/N$ frente a $1/\sqrt{N}$.
- [Giovannetti, Lloyd & Maccone, *Advances in Quantum Metrology*, Nature Photonics 5, 222 (2011)](https://arxiv.org/abs/1102.2318) — revisión canónica de escalado, recursos y primeros análisis de imperfecciones.
- [Huelga et al., *On the Improvement of Frequency Standards with Quantum Entanglement*, PRL 79, 3865 (1997)](https://arxiv.org/abs/quant-ph/9707014) — referencia original del efecto destructivo del desfase independiente en Ramsey/GHZ.
- [Demkowicz-Dobrzanski, Kolodynski & Guta, *The elusive Heisenberg limit*, Nature Communications 3, 1063 (2012)](https://arxiv.org/abs/1201.3940) — cotas SDP: bajo decoherencia la ventaja suele ser constante.
- [Demkowicz-Dobrzanski, Jarzyna & Kolodynski, *Quantum limits in optical interferometry*, Progress in Optics 60, 345 (2015)](https://arxiv.org/abs/1405.7703) — trata pérdida, difusión de fase y visibilidad; puente teoría-experimento óptico.
- [Zhou, Zhang, Preskill & Jiang, *Achieving the Heisenberg limit using QEC*, Nature Communications 9, 78 (2018)](https://arxiv.org/abs/1706.02445) — condición necesaria/suficiente para recuperar HL con QEC bajo ruido de Markov.
- [Demkowicz-Dobrzanski, Czajkowski & Sekatski, *Adaptive quantum metrology under general Markovian noise*, PRX 7, 041009 (2017)](https://arxiv.org/abs/1704.06280) — criterio HNLS y límite $1/\sqrt{T}$ sin QEC.
- [Jeske, Cole & Huelga, *Quantum metrology in the presence of spatially correlated noise*, New J. Phys. 16, 073039 (2014)](https://arxiv.org/abs/1307.6301) — muestra que correlaciones espaciales pueden restaurar HL.
- [Kurdzialek, Albarelli & Demkowicz-Dobrzanski, *Universal bounds for quantum metrology in the presence of correlated noise*, PRL 135, 130801 (2025)](https://arxiv.org/abs/2410.01881) — cotas modernas para combs con correlaciones temporales/espaciales.
- [Zhou, *Limits of noisy quantum metrology with restricted quantum controls*, PRL 133, 170801 (2024)](https://arxiv.org/abs/2402.18765) — demuestra necesidad de QEC para HL bajo controles restringidos.
- [Sahu, Xu & Zhou, *Achieving the Heisenberg limit using fault-tolerant quantum error correction* (2026)](https://arxiv.org/abs/2601.05457) — umbral fault-tolerant con errores en todas las operaciones.
- [Wang et al., *Resource Count Restores the Heisenberg Limit in Quantum Metrology* (2026)](https://arxiv.org/abs/2612.01666) — define $C$ y desmonta escalados super-Heisenberg mal normalizados.
- [Montenegro et al., *Review: Quantum Metrology and Sensing with Many-Body Systems*, Physics Reports 1134, 1-62 (2025)](https://arxiv.org/abs/2408.15323) — revisión 2025 de recursos many-body, criticalidad y coste temporal.
- [Ghosh et al., *Journey in quantum metrology and sensing from foundations to applications: a review* (2026)](https://arxiv.org/abs/2605.21702v2) — revisión 2026 con QEC, Bayesian, multi-parámetro y plataformas.
- [Loughlin et al., *Noise-Resilient Quantum Metrology* (2025/2026)](https://arxiv.org/abs/2509.25384) — diseño extremo a extremo con escalado Heisenberg sin pérdida y por debajo de SQL en práctica.

## Checklist final para reclamar ventaja (resumen)

1. Definir parámetro $\theta$, rango de validez y estimador (local vs Bayesian).
2. Escribir $F_Q$, CRB con $m$ shots y,QFI del **canal ruidoso**.
3. Línea base clásica óptima con **idénticos** $N$, $T$, ancho de banda, energía y shots.
4. Optimizar $T$ por separado; no comparar $T_{\rm clásico}$ con $T_{\rm cuántico}$ arbitrario.
5. Reportar $\Delta\theta$, no solo $F_Q$; dar media, desvío, varianza, `seed`, backend.
6. Medir y publicar $T_1,T_2$, pérdida, eficiencia, visibilidad y deriva; ajustar modelo de ruido.
7. Verificar sesgo y saturación de CRB con datos finitos; usar cotas no-asintóticas si aplica.
8. Contar recursos de preparación/QEC/postselección en el denominador.
9. Etiquetas obligatorias: `simulación ideal`, `simulación ruidosa`, `hardware real`; `física estándar` vs `exploratorio`.
10. Solo decir "Heisenberg" si el exponente sobre recursos totales es $\alpha\simeq 1$; si es factor constante, decir "realzado por debajo de SQL" y cuantificar el factor.
