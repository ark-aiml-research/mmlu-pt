# Tabela 1 no corpo: mudanças para o Overleaf

Base: `acl_latex.tex` do zip (9). Testado com pdflatex (34 páginas, sem avisos): Conclusão termina na p. 8 com 1 linha de folga. Arquivo para enviar: `figures/areas.pdf` (de `ablations/results/figures/areas.pdf`). Tabelas geradas por `ablations/results/make_results.py` (`tables/main.tex`, `full.tex`, `micro.tex`).

## 1. Resumo (só se o Overleaf ainda tiver o resumo atual)

**Onde:** `\begin{abstract}`, penúltima frase.

**Antes:**

```latex
outside its panel by 6.5 to 34.5 points
```

**Depois:**

```latex
outside its panel by 5.6 to 34.3 points
```

## 2. Introdução

**Onde:** §1, parágrafo "We evaluate 21 instruction-tuned models…", última frase.

**Antes:**

```latex
outside its selection panel by 6.5 to 34.5 points
```

**Depois:**

```latex
outside its selection panel by 5.6 to 34.3 points
```

## 3. Tabela 1 nova (§5)

**Onde:** §5, logo após `\section{Results}` `\label{sec:results}`. Apague a frase "Table~\ref{tab:main} reports macro accuracy for every model and protocol." e todo o bloco `\begin{table*}[ht]` … `\label{tab:main}` `\end{table*}`, e cole no lugar:

**Depois:**

```latex
\begin{table}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
& \multicolumn{3}{c}{High school} & \multicolumn{3}{c}{Undergraduate} \\
\cmidrule(lr){2-4}\cmidrule(l){5-7}
Model & Direct & CoT & Hard & Direct & CoT & Hard \\
\midrule
\multicolumn{7}{@{}l}{\emph{Proprietary}} \\
Gemini 3.8 Flash$^\dagger$ & 89.9 & 91.2 & 78.9 & 91.1 & 91.0 & 73.7 \\
\quad + reasoning & 93.3 & -- & 84.1 & 91.8 & -- & 76.3 \\
Gemini 2.5 Flash & 72.3 & 75.4 & 53.0 & 81.4 & 82.0 & 54.1 \\
\midrule
\multicolumn{7}{@{}l}{\emph{Gemma 4}} \\
\quad 31B$^\dagger$ & 69.4 & \textbf{84.7} & 40.3 & \textbf{79.9} & \textbf{84.5} & \textbf{44.5} \\
\quad\quad + reasoning & 88.3 & -- & 72.9 & 86.7 & -- & 62.5 \\
\quad 26B-A4B & 66.3 & 80.6 & 39.6 & 76.3 & 81.1 & 44.0 \\
\quad 12B & 62.2 & 78.1 & 34.5 & 71.3 & 77.3 & 37.0 \\
\quad E4B & 55.4 & 67.8 & 31.5 & 62.8 & 68.0 & 32.5 \\
\quad E2B & 48.6 & 56.9 & 30.9 & 52.3 & 57.2 & 29.7 \\
\midrule
\multicolumn{7}{@{}l}{\emph{Qwen3.5}} \\
\quad 35B-A3B & 65.9 & 77.1 & 42.4 & 73.7 & 78.2 & 40.1 \\
\quad 27B$^\dagger$ & \textbf{71.0} & 78.8 & \textbf{44.7} & 77.3 & 80.2 & 38.3 \\
\quad\quad + reasoning & 86.2 & -- & 68.5 & 83.5 & -- & 55.9 \\
\quad 9B & 59.1 & 71.6 & 35.0 & 66.3 & 70.9 & 33.3 \\
\quad 4B & 57.2 & 66.7 & 34.2 & 62.9 & 65.2 & 32.7 \\
\quad 2B & 46.5 & 48.6 & 30.0 & 47.6 & 48.0 & 28.0 \\
\quad 0.8B & 37.6 & 37.7 & 26.0 & 38.1 & 36.6 & 26.6 \\
\midrule
\multicolumn{7}{@{}l}{\emph{Nemotron 3 Nano}} \\
\quad 30B-A3B & 53.6 & 56.9 & 33.5 & 58.3 & 59.0 & 32.4 \\
\quad\quad + reasoning & 75.1 & -- & 56.8 & 72.3 & -- & 46.2 \\
\quad 4B & 47.2 & 46.9 & 28.6 & 48.5 & 47.3 & 28.7 \\
\midrule
\multicolumn{7}{@{}l}{\emph{Llama 3}} \\
\quad 3.1 8B & 50.0 & 50.2 & 29.2 & 53.1 & 51.0 & 30.3 \\
\quad 3.2 3B & 43.7 & 39.9 & 28.7 & 42.9 & 40.6 & 27.1 \\
\quad 3.2 1B & 32.2 & 30.5 & 23.6 & 30.6 & 28.3 & 25.0 \\
\midrule
\multicolumn{7}{@{}l}{\emph{Tucano2}} \\
\quad 3.7B & 53.9 & 45.2 & 32.6 & 54.0 & 47.8 & 31.2 \\
\quad 1.5B & 43.1 & 39.7 & 27.3 & 39.2 & 36.9 & 26.5 \\
\quad 0.5B & 38.7 & 34.9 & 27.0 & 31.5 & 32.7 & 23.9 \\
\bottomrule
\end{tabular}
\caption{Five-shot macro accuracy (\%). Hard: Hard subset, direct prompt;
+~reasoning: native reasoning. Bold: best open-weight model; $^\dagger$Hard
panel model. Zero-shot: Table~\ref{tab:full}.}
\label{tab:main}
\end{table}
```

## 4. §5.1 Main Results, início do parágrafo

**Onde:** `\label{sec:main-results}`, primeira frase.

**Antes:**

```latex
Gemini 3.8 Flash scores between 89.9 and 93.3 under every protocol
```

**Depois:**

```latex
Table~\ref{tab:main} gives five-shot macro accuracy, and Table~\ref{tab:full} in Appendix~\ref{app:full} adds the zero-shot results. Gemini 3.8 Flash scores between 89.9 and 93.3 under every protocol
```

## 5. §5.1, números que a Tabela 1 já mostra

**Onde:** mesmo parágrafo, segunda frase.

**Antes:**

```latex
at the high-school level (71.0 in five-shot), while Gemma~4 31B leads CoT at both levels (85.5 and 84.8 in zero-shot) and reaches
```

**Depois:**

```latex
at the high-school level, while Gemma~4 31B leads CoT at both levels and reaches
```

## 6. §5.1, Gemini 2.5 Flash

**Onde:** mesmo parágrafo, terceira frase.

**Antes:**

```latex
Gemini 2.5 Flash, run without reasoning, scores 75.4 and 82.0 with five-shot CoT, below Gemma~4 31B.
```

**Depois:**

```latex
Gemini 2.5 Flash, run without reasoning, stays below Gemma~4 31B with CoT.
```

## 7. §5.1, Llama 3.2 1B

**Onde:** mesmo parágrafo, última frase.

**Antes:**

```latex
stays about 10 points above chance (32.2 and 30.6 in direct five-shot), so
```

**Depois:**

```latex
stays about 10 points above chance, so
```

## 8. §5.2 Scale and Model Families, referência à Figura 3

**Onde:** `\label{sec:scale}`, primeira frase.

**Antes:**

```latex
with and without CoT (Figure~\ref{fig:scaling}).
```

**Depois:**

```latex
with and without CoT (Figure~\ref{fig:scaling} in Appendix~\ref{app:full}).
```

## 9. §5.2, números que a Tabela 1 já mostra (1/2)

**Onde:** mesmo parágrafo, segunda frase.

**Antes:**

```latex
Qwen3.5 4B (57.2 and 62.9) and Gemma~4 E4B (55.4 and 62.8) are 8 to 14 points above Nemotron~3 Nano 4B (47.2 and 48.5).
```

**Depois:**

```latex
Qwen3.5 4B and Gemma~4 E4B are 8 to 14 points above Nemotron~3 Nano 4B.
```

## 10. §5.2, números que a Tabela 1 já mostra (2/2)

**Onde:** mesmo parágrafo, última frase.

**Antes:**

```latex
Tucano2 3.7B (53.9 and 54.0) is 10 to 11 points above Llama~3.2 3B (43.7 and 42.9) and
```

**Depois:**

```latex
Tucano2 3.7B is 10 to 11 points above Llama~3.2 3B and
```

## 11. Figura 3 (escala) sai do §5.2

**Onde:** §5.2, logo após o parágrafo. Apague o bloco inteiro `\begin{figure}[t]` … `\label{fig:scaling}` `\end{figure}`; ele volta no Apêndice J (item 18).

## 12. §5.3, comparação 0 vs 5-shot

**Onde:** `\label{sec:prompting}`, segundo parágrafo ("Demonstrations are…").

**Antes:**

```latex
by 10.9 to 12.7 points, whereas
```

**Depois:**

```latex
by 10.9 to 12.7 points (Table~\ref{tab:full}), whereas
```

## 13. §5.4 Native Reasoning

**Onde:** `\label{sec:reasoning}`, primeira frase.

**Antes:**

```latex
(bottom of Table~\ref{tab:main})
```

**Depois:**

```latex
(the +~reasoning rows of Table~\ref{tab:main})
```

## 14. Figura 4 (áreas): mover para antes do §5.5 e legenda em 3 linhas

**Onde:** Apague o bloco `\begin{figure*}[t]` … `\label{fig:areas}` `\end{figure*}` do início do §6 (logo após "…for the four models evaluated with native reasoning.") e cole este bloco imediatamente antes de `\subsection{The Hard Subset}`. Uma `figure*` só sobe para o topo da página seguinte à da sua definição; o §6 agora começa na p. 8, então a figura definida ali iria para a p. 9. Envie também o novo `figures/areas.pdf` (mais baixo).

**Depois:**

```latex
\begin{figure*}[t]
\centering
\includegraphics[width=\textwidth]{\PaperFigDir/areas.pdf}
\caption{Five-shot accuracy (\%) per macro area of the four models with native
reasoning, under direct answering, CoT and native reasoning (Reason.). HS: high
school; UG: undergraduate; test questions in parentheses. Misc.\ pools 96
high-school questions on programming and physical education. All models:
Appendix~\ref{app:full}.}
\label{fig:areas}
\end{figure*}
```

## 15. §5.5 The Hard Subset, primeira frase (Hard em five-shot)

**Onde:** `\label{sec:hard-results}`.

**Antes:**

```latex
On the Hard subset, the 18 models outside the panel lose 7.4 to 27.9 points at high-school and 6.5 to 34.5 at the undergraduate level, and their ranking is largely preserved, with Spearman correlations of 0.942 and 0.979 with the full test set.
```

**Depois:**

```latex
On the Hard subset, in direct five-shot answering, the 18 models outside the panel lose 8.6 to 27.7 points at high-school and 5.6 to 34.3 at the undergraduate level, and their ranking is largely preserved, with Spearman correlations of 0.973 and 0.996 with the full test set.
```

## 16. §5.5, modelos perto do acaso

**Onde:** mesmo parágrafo, segunda frase.

**Antes:**

```latex
with three within 5 points of it at each level
```

**Depois:**

```latex
with two within 5 points of it at each level
```

## 17. §5.5, CoT e raciocínio no Hard (five-shot)

**Onde:** mesmo parágrafo.

**Antes:**

```latex
CoT raises Gemma~4 31B from 33.0 to 67.6 and Qwen3.5 27B from 44.8 to 57.5, and native reasoning brings them to 72.1 and 68.1.
```

**Depois:**

```latex
CoT raises Gemma~4 31B from 40.3 to 67.2 and Qwen3.5 27B from 44.7 to 57.8, and native reasoning brings them to 72.9 and 68.5.
```

## 18. Apêndice J (Full Results): parágrafo inicial

**Onde:** `\label{app:full}`. Corrige também o "give".

**Antes:**

```latex
Table~\ref{tab:micro} gives micro accuracy, the mean over questions, for every model and protocol; it favours models that are strong in law, which holds 36.0\% of the undergraduate questions. Table~\ref{tab:areas} give five-shot accuracy per macro area, and Table~\ref{tab:missing} the share of responses without the requested answer line.
```

**Depois:**

```latex
Table~\ref{tab:full} gives macro accuracy for every model and protocol, with zero and five demonstrations, on the test set and on the Hard subset, and Figure~\ref{fig:scaling} plots five-shot accuracy against model size. Table~\ref{tab:micro} gives micro accuracy, the mean over questions; it favours models that are strong in law, which holds 36.0\% of the undergraduate questions. Table~\ref{tab:areas} gives five-shot accuracy per macro area, and Table~\ref{tab:missing} the share of responses without the requested answer line.
```

## 19. Apêndice J: Figura 3 (escala) e a tabela completa nova

**Onde:** logo após o parágrafo do item 18, antes do bloco da `tab:micro`:

**Depois:**

```latex
\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{\PaperFigDir/scaling.pdf}
\caption{Five-shot macro accuracy against size for the open-weight families,
with direct answering (filled markers, solid lines) and CoT (hollow markers,
dashed lines). Triangles: mixture-of-experts models, at their total size;
Gemma~4 E2B and E4B are placed at their effective size. Horizontal lines:
Gemini models (direct, five-shot) and uniform guessing.}
\label{fig:scaling}
\end{figure}

\begin{table*}[tp]
\centering
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lrrrrrrrrrrrr@{}}
\toprule
& \multicolumn{6}{c}{High school} & \multicolumn{6}{c}{Undergraduate} \\
\cmidrule(lr){2-7}\cmidrule(l){8-13}
& \multicolumn{2}{c}{Direct} & \multicolumn{2}{c}{CoT} & \multicolumn{2}{c}{Hard} & \multicolumn{2}{c}{Direct} & \multicolumn{2}{c}{CoT} & \multicolumn{2}{c}{Hard} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(l){12-13}
Model & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 \\
\midrule
Random & 20.9 & 20.9 & 20.9 & 20.9 & 21.0 & 21.0 & 21.1 & 21.1 & 21.1 & 21.1 & 21.1 & 21.1 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Proprietary}} \\
Gemini 3.8 Flash$^\dagger$ & 93.2 & 89.9 & 93.1 & 91.2 & 83.5 & 78.9 & 91.7 & 91.1 & 91.6 & 91.0 & 75.3 & 73.7 \\
Gemini 2.5 Flash & 66.1 & 72.3 & 70.7 & 75.4 & 44.1 & 53.0 & 76.3 & 81.4 & 79.0 & 82.0 & 45.7 & 54.1 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Gemma 4}} \\
\quad 31B$^\dagger$ & 56.7 & 69.4 & \textbf{85.5} & \textbf{84.7} & 25.7 & 40.3 & 75.0 & \textbf{79.9} & \textbf{84.8} & \textbf{84.5} & 36.7 & \textbf{44.5} \\
\quad 26B-A4B & 55.4 & 66.3 & 81.6 & 80.6 & 26.3 & 39.6 & 73.1 & 76.3 & 81.6 & 81.1 & 39.0 & 44.0 \\
\quad 12B & 50.7 & 62.2 & 78.5 & 78.1 & 22.9 & 34.5 & 66.0 & 71.3 & 77.9 & 77.3 & 31.4 & 37.0 \\
\quad E4B & 52.1 & 55.4 & 66.6 & 67.8 & 28.7 & 31.5 & 61.3 & 62.8 & 69.2 & 68.0 & 29.9 & 32.5 \\
\quad E2B & 42.6 & 48.6 & 57.7 & 56.9 & 21.6 & 30.9 & 50.8 & 52.3 & 59.0 & 57.2 & 26.5 & 29.7 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Qwen3.5}} \\
\quad 35B-A3B & 66.0 & 65.9 & 76.9 & 77.1 & 43.3 & 42.4 & 73.9 & 73.7 & 78.0 & 78.2 & \textbf{40.6} & 40.1 \\
\quad 27B$^\dagger$ & \textbf{70.3} & \textbf{71.0} & 77.8 & 78.8 & \textbf{44.9} & \textbf{44.7} & \textbf{77.0} & 77.3 & 79.8 & 80.2 & 37.6 & 38.3 \\
\quad 9B & 62.5 & 59.1 & 70.8 & 71.6 & 39.8 & 35.0 & 67.6 & 66.3 & 70.8 & 70.9 & 35.8 & 33.3 \\
\quad 4B & 56.9 & 57.2 & 63.8 & 66.7 & 34.5 & 34.2 & 62.6 & 62.9 & 65.1 & 65.2 & 33.1 & 32.7 \\
\quad 2B & 44.5 & 46.5 & 46.7 & 48.6 & 27.1 & 30.0 & 47.9 & 47.6 & 49.4 & 48.0 & 28.5 & 28.0 \\
\quad 0.8B & 35.8 & 37.6 & 33.4 & 37.7 & 25.1 & 26.0 & 38.0 & 38.1 & 36.0 & 36.6 & 26.9 & 26.6 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Nemotron 3 Nano}} \\
\quad 30B-A3B & 54.1 & 53.6 & 55.8 & 56.9 & 35.0 & 33.5 & 56.9 & 58.3 & 58.9 & 59.0 & 31.9 & 32.4 \\
\quad 4B & 48.4 & 47.2 & 47.2 & 46.9 & 29.9 & 28.6 & 49.7 & 48.5 & 49.3 & 47.3 & 28.6 & 28.7 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Llama 3}} \\
\quad 3.1 8B & 48.9 & 50.0 & 50.0 & 50.2 & 30.0 & 29.2 & 52.1 & 53.1 & 53.1 & 51.0 & 29.8 & 30.3 \\
\quad 3.2 3B & 44.0 & 43.7 & 39.1 & 39.9 & 28.4 & 28.7 & 43.2 & 42.9 & 40.9 & 40.6 & 28.2 & 27.1 \\
\quad 3.2 1B & 31.6 & 32.2 & 30.6 & 30.5 & 25.4 & 23.6 & 31.8 & 30.6 & 30.2 & 28.3 & 24.3 & 25.0 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Tucano2}} \\
\quad 3.7B & 43.9 & 53.9 & 45.9 & 45.2 & 25.3 & 32.6 & 48.5 & 54.0 & 44.2 & 47.8 & 27.5 & 31.2 \\
\quad 1.5B & 37.9 & 43.1 & 33.8 & 39.7 & 24.9 & 27.3 & 37.8 & 39.2 & 33.2 & 36.9 & 24.6 & 26.5 \\
\quad 0.5B & 32.4 & 38.7 & 35.5 & 34.9 & 22.0 & 27.0 & 34.3 & 31.5 & 34.8 & 32.7 & 23.0 & 23.9 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Native reasoning (direct prompt)}} \\
Gemini 3.8 Flash & 93.1 & 93.3 & -- & -- & 83.5 & 84.1 & 91.8 & 91.8 & -- & -- & 76.0 & 76.3 \\
Gemma 4 31B & 87.4 & 88.3 & -- & -- & 71.4 & 72.9 & 86.8 & 86.7 & -- & -- & 62.9 & 62.5 \\
Qwen3.5 27B & 86.0 & 86.2 & -- & -- & 67.7 & 68.5 & 83.6 & 83.5 & -- & -- & 55.7 & 55.9 \\
Nemotron 3 Nano 30B-A3B & 73.0 & 75.1 & -- & -- & 55.4 & 56.8 & 70.0 & 72.3 & -- & -- & 43.8 & 46.2 \\
\bottomrule
\end{tabular}
\caption{Macro accuracy (\%) by academic level for every protocol, with zero or
five demonstrations. Direct and CoT: answer-only and chain-of-thought prompts on
the test set. Hard: direct answering on the Hard subset or, in the last block,
native reasoning. High-school averages pool computing and health sciences into
a Miscellaneous group (Section~\ref{sec:scoring}). Bold: best open-weight model
in each column. $^\dagger$Model of the Hard panel; its Hard score is
conditioned on its own answers. 95\% confidence intervals on the test set are
at most $\pm$2.3 (high school) and $\pm$0.8 (undergraduate) points.}
\label{tab:full}
\end{table*}
```

## 20. Apêndice J: tabela de micro accuracy

**Onde:** substitua o bloco inteiro `\begin{table*}[t]` … `\label{tab:micro}` `\end{table*}` por este. A coluna "Hard" antiga era a média de 0/5-shot no teste completo, não no Hard, e a linha Random mostrava o acaso em macro.

**Depois:**

```latex
\begin{table*}[t]
\centering
\footnotesize
\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{@{}lrrrrrrrrrrrr@{}}
\toprule
& \multicolumn{6}{c}{High school} & \multicolumn{6}{c}{Undergraduate} \\
\cmidrule(lr){2-7}\cmidrule(l){8-13}
& \multicolumn{2}{c}{Direct} & \multicolumn{2}{c}{CoT} & \multicolumn{2}{c}{Hard} & \multicolumn{2}{c}{Direct} & \multicolumn{2}{c}{CoT} & \multicolumn{2}{c}{Hard} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(l){12-13}
Model & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 & 0 & 5 \\
\midrule
Random & 21.1 & 21.1 & 21.1 & 21.1 & 21.1 & 21.1 & 22.1 & 22.1 & 22.1 & 22.1 & 22.2 & 22.2 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Proprietary}} \\
Gemini 3.8 Flash$^\dagger$ & 91.7 & 89.7 & 91.3 & 90.2 & 84.2 & 80.5 & 92.9 & 92.2 & 92.7 & 92.0 & 80.6 & 78.7 \\
Gemini 2.5 Flash & 64.3 & 72.9 & 70.9 & 75.9 & 36.0 & 50.7 & 78.3 & 82.4 & 80.1 & 81.9 & 49.3 & 57.3 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Gemma 4}} \\
\quad 31B$^\dagger$ & 57.2 & 69.3 & 83.8 & 82.5 & 18.7 & 41.8 & 78.8 & 81.2 & 84.4 & 84.0 & 42.3 & 48.7 \\
\quad 26B-A4B & 55.5 & 64.8 & 79.6 & 79.4 & 21.3 & 37.8 & 75.7 & 77.3 & 80.8 & 80.3 & 43.2 & 47.4 \\
\quad 12B & 51.6 & 61.5 & 77.0 & 76.9 & 17.9 & 33.9 & 68.4 & 71.4 & 75.3 & 74.9 & 34.1 & 38.6 \\
\quad E4B & 52.5 & 56.3 & 66.0 & 66.7 & 23.3 & 29.8 & 61.4 & 62.2 & 66.3 & 64.9 & 30.0 & 32.5 \\
\quad E2B & 43.0 & 46.7 & 56.0 & 55.8 & 18.4 & 25.6 & 50.4 & 51.1 & 55.8 & 53.7 & 26.9 & 29.5 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Qwen3.5}} \\
\quad 35B-A3B & 66.0 & 65.2 & 76.1 & 76.5 & 40.0 & 38.6 & 72.9 & 73.0 & 75.0 & 75.1 & 39.6 & 39.7 \\
\quad 27B$^\dagger$ & 68.9 & 69.5 & 76.3 & 79.0 & 40.9 & 42.2 & 75.8 & 76.3 & 77.0 & 77.2 & 34.2 & 35.4 \\
\quad 9B & 61.6 & 59.6 & 70.5 & 70.6 & 35.7 & 32.0 & 65.9 & 65.6 & 67.0 & 67.0 & 34.6 & 32.7 \\
\quad 4B & 57.0 & 57.5 & 64.5 & 66.1 & 32.4 & 32.6 & 60.8 & 61.1 & 61.1 & 60.8 & 32.2 & 31.8 \\
\quad 2B & 44.5 & 46.1 & 48.3 & 48.8 & 24.1 & 27.2 & 46.6 & 46.5 & 46.3 & 45.3 & 28.1 & 28.0 \\
\quad 0.8B & 37.2 & 38.0 & 35.3 & 36.6 & 25.0 & 24.0 & 37.4 & 37.9 & 35.0 & 35.5 & 26.9 & 26.5 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Nemotron 3 Nano}} \\
\quad 30B-A3B & 52.8 & 53.4 & 56.5 & 57.9 & 30.5 & 30.5 & 55.0 & 56.2 & 55.4 & 55.1 & 31.2 & 31.0 \\
\quad 4B & 47.0 & 46.8 & 47.6 & 47.5 & 26.4 & 26.1 & 47.4 & 46.5 & 46.2 & 43.9 & 28.4 & 28.3 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Llama 3}} \\
\quad 3.1 8B & 48.8 & 48.7 & 49.2 & 50.4 & 27.1 & 25.7 & 51.2 & 52.4 & 51.7 & 49.6 & 29.5 & 29.6 \\
\quad 3.2 3B & 43.5 & 42.4 & 38.5 & 40.5 & 26.0 & 24.9 & 43.2 & 42.8 & 40.5 & 39.0 & 28.4 & 27.4 \\
\quad 3.2 1B & 32.2 & 31.9 & 30.4 & 29.8 & 24.8 & 23.9 & 32.4 & 31.3 & 30.7 & 28.6 & 25.6 & 25.5 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Tucano2}} \\
\quad 3.7B & 42.6 & 52.1 & 44.2 & 45.1 & 20.7 & 27.1 & 47.2 & 50.1 & 42.7 & 46.7 & 27.3 & 30.0 \\
\quad 1.5B & 37.9 & 43.1 & 34.3 & 39.6 & 22.4 & 24.0 & 38.4 & 36.3 & 33.1 & 36.4 & 25.7 & 26.0 \\
\quad 0.5B & 33.5 & 36.2 & 35.6 & 34.4 & 19.9 & 22.9 & 35.1 & 31.7 & 35.4 & 33.0 & 23.9 & 24.3 \\
\midrule
\multicolumn{13}{@{}l}{\emph{Native reasoning (direct prompt)}} \\
Gemini 3.8 Flash & 91.7 & 91.9 & -- & -- & 84.4 & 84.6 & 93.0 & 93.1 & -- & -- & 81.3 & 81.6 \\
Gemma 4 31B & 85.9 & 86.2 & -- & -- & 73.5 & 74.2 & 86.9 & 86.6 & -- & -- & 66.2 & 65.4 \\
Qwen3.5 27B & 83.6 & 83.9 & -- & -- & 69.7 & 70.2 & 80.7 & 80.5 & -- & -- & 52.9 & 52.7 \\
Nemotron 3 Nano 30B-A3B & 71.3 & 74.2 & -- & -- & 55.6 & 60.4 & 64.8 & 66.7 & -- & -- & 40.3 & 42.1 \\
\bottomrule
\end{tabular}
\caption{Micro accuracy (\%), the mean over questions, with the layout of
Table~\ref{tab:full}.}
\label{tab:micro}
\end{table*}
```

## 21. Apêndice K (Base Models): legenda da `tab:base`

**Onde:** `\label{tab:base}`, legenda.

**Antes:**

```latex
counterpart (Table~\ref{tab:main})
```

**Depois:**

```latex
counterpart (Table~\ref{tab:full})
```
