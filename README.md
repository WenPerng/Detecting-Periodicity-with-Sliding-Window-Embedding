# Detecting Periodicity with Sliding Windows

Wen Perng, UIN: 653140532 \
Department of Electrical & Computer Engineering, University of Illinois, Urbana-Champaign

---

This ``README.md`` file is the report to the final project of the course ***ECE598 Introduction to Topological Data Analysis*** offered in Fall 2026 by Prof. [Yuliy Baryshnikov](https://ymb.web.illinois.edu/) at the University of Illinois, Urbana-Champaign. The notebook ``figures.ipynb`` generates all the figures used in this report. The powerpoint ``TDA_final_proj_presentation.pptx`` is the slides to the presentation.

> Note: Some $\LaTeX$ displays are not rendered correctly with GitHub's Markdown parser. For the corret render, one should use a less strict Markdown previewer such as VSCode's.

## Abstract
The ***SW1PerS*** algorithm [[1]](#references) embeds snippets of a time series signal in a high-dimensional space via the sliding-window embedding [[2]](#references). By analyzing the topology of this embedding, specifically its one-dimensional persistent homology, one is able to detect the periodicity and other properties of the time series in a shape-agnostic way.

In this project, we look at the theory behind the sliding-window embedding, and build a geometric intuition of its effects from ground up. Then, we apply it to synthetic data to test out our understanding. Next, we apply it to real data, namely the yearly sunspot count and the ECG signal to test for their periodicity. Finally, as a further application, we combine the sliding-window embedding with circular coordinates from its cohomology to align the beats to the ECG signal.

## Introduction
Methods for identifying periodicity within a time series should be robust against noise, damping, trending, limited sampling density, and be waveform-agnostic. Existing methods include comparing against sinusoidal bases, comparing against user-specified reference curves, and spectral-based.

The SW1PerS algorithm proposed by Perea--Deckard--Haase--Harer (2015) [[1]](#references) utilizes the one-dimensional persistent homology between snippets of the time series to identify periodicities in a shape-agnostic, damping resistent manner. The algorithm builds upon the sliding-window embedding [[2]](#references) that maps a function $f:[0,2\pi]\rightarrow\mathbb{R}$ into

$$
\begin{equation}
    \mathrm{SW}_{M,\tau}f(t) \vcentcolon= \left[\begin{matrix}
        \cos(t) \\ \cos(t + \tau) \\ \vdots \\ \cos(t + M\tau)
    \end{matrix}\right],
\end{equation}
$$

where $M+1$ is the dimension of the embedding space and $\tau > 0$ is a time delay.

Specifically, SW1PerS first performs the normalized and mean-centered embedding $\mathcal{E}$:

$$
\begin{align}
    \mathcal{E}_{M,\tau}f(t) &\vcentcolon= \left(\mathcal{N} \circ \mathcal{C} \circ \mathrm{SW}_{M,\tau}\right)f(t), \\
    \mathcal{N}(\boldsymbol{x}) &\vcentcolon= \boldsymbol{x} / \|\boldsymbol{x}\|, \\
    \mathcal{C}(\boldsymbol{x}) &\vcentcolon= \boldsymbol{x} - \frac{\boldsymbol{x}^\mathsf{T} \boldsymbol{1}}{M + 1} \boldsymbol{1},
\end{align}
$$

where $\boldsymbol{1}$ is the $(M+1) \times 1$ vector of ones, $\mathcal{C}:\mathbb{R}^{M+1}\rightarrow\mathbb{R}^{M+1}$ is the mean-centering map, and $\mathcal{N}$ is the normalization map. Then, the algorithm specify parameters:

- $L$: The degree, equivalent to the number of cycles within the interval $t \in [0,2\pi)$. For example, $f(t) = \cos(Lt)$ is of degree $L$.
- $M$: The dimension of the sliding-window embedding is given by $M+1$. Intuitively, the larger $M$ is, the more detail the embedding retains.
- $\tau$: Time delay of the sliding-window embedding. It is set to $\tau = \frac{2\pi}{(M+1)L}$ by default.
- A prime $p$ that does not divide $2\pi/L$, with which we compute the homology over $\mathbb{F}_p$, chosen to be $p=11$ by default.

A point cloud is formed by sampling $\mathcal{E}_{M,\tau}f(t)$ over the points

$$
\begin{equation}
    t \in \left\{k \cdot \frac{2\pi - M\tau}{N-1}: k=0\sim N-1\right\},
\end{equation}
$$

where $N$ is the number of sampled points, set to $200$ by default. Last, from the point cloud formed, the algorithm generates the Vietoris--Rips filtration and compute its dominant one-dimensional persistent homology $P\!H_1$, say $(b,d)$. Last, a $L$-periodicity score is given, typically set to $(d-b) / \sqrt{3}$: the smaller the score is, the less $L$-periodic the function is, and vice versa for larger scores.

This methodology is intuitive. Each $t$ of the sliding-window embedding embeds a discretized window $[t,t+M\tau]$ of the signal into an $(M+1)$-dimensional space. If the signal does have periodicity, then the embedding goes back to itself, and forms a loop. The dominance of such a loop is then measured via the periodicity score. The embedding should be shape agnostic in the sense that the mean-centering removes the trending of the signal, and the normalization makes the embedding scale-agnostic.

In the [next section](#code-implementation-and-reproducibility), we walk over the supplementary file ``figures.ipynb`` that generates all the figures in this report. After that, we discuss the [theoretical details](#theory-questions). We elaborate on the exact mathematical details to the sliding-window embedding, while also establishing some intuitions to the follow-up results. In the section titled [*Core Tasks*](#core-tasks), we add the mean-centering and normalizaiton procedure to the sliding-window embedding, resulting in the SW1PerS algorithm. We analyze the persistent-homological properties of SW1PerS and apply it to both synthetic and real data, verifying our theoretical results experimentally. Finally, in the section titled [*Extensions*](#extensions), we consider some relevant topics to the sliding-window embedding while also extending it to obtain the phase of a signal. The sections [*Conclusions*](#conclusions), [*References*](#references), and [*Appendix*](#appendix) are at the end of this file.

## Code Implementation and Reproducibility

Open this folder in VScode or other IDEs and run:

```python
figures.ipynb
```

This generates all the python figures presented in this final project report. The figures are saved in the repository

```python
./figures
```

## Theory Questions

In this section, we discuss theoretical questions about the sliding-window embedding that help us with establish the basic notion of the effect of the map. Specifically, we consider the behavior of the one-dimensional homology group of the embedding under different parameters ($L$, $M$, $\tau$, $N$, and etc.).

### Question 1
> For $f(t) = \cos(t)$, show that the sliding-window point cloud lies on an ellipse in a $2$-plane of $\mathbb{R}^{M + 1}$, and compute its semi-axes as functions of $M$ and $\tau$.

Let us write down explicitly the sliding-window point cloud: by the identity $\cos(x + y) = \cos(x)\cos(y) - \sin(x)\sin(y)$,

$$
\begin{align}
    \mathrm{SW}_{M,\tau}f(t) = \left[\begin{matrix}
        \cos(t) \\ \cos(t + \tau) \\ \vdots \\ \cos(t + M\tau)
    \end{matrix}\right] &= \cos(t) \left[\begin{matrix}
        1 \\ \cos(\tau) \\ \vdots \\ \cos(M\tau)
    \end{matrix}\right] - \sin(t) \left[\begin{matrix}
        0 \\ \sin(\tau) \\ \cdots \\ \sin(M\tau)
    \end{matrix}\right] \\
    &= \cos(t) \boldsymbol{u} - \sin(t) \boldsymbol{v}. \notag
\end{align}
$$

The locus $t \mapsto \mathrm{SW}_{M,\tau}f(t)$ is an ellipse. The two spanning vector are defined as

$$
\begin{equation}
    \boldsymbol{u} = \left[\begin{matrix}
        1 \\ \cos(\tau) \\ \cdots \\ \cos(M\tau)
    \end{matrix}\right], \text{ and }
    \boldsymbol{v} = \left[\begin{matrix}
        0 \\ \sin(\tau) \\ \cdots \\ \sin(M\tau)
    \end{matrix}\right].
\end{equation}
$$

It is trivial to see that the two vectors $\boldsymbol{u}$ and $\boldsymbol{v}$ are linearly independent, thus spanning an ellipse over a $2$-plane. However, the two vectors are not necessarily perpendicular. To further obtain the semi-axes of the ellipse, we rewrite the embedding as

$$
\mathrm{SW}_{M,\tau}f(t) = \left[\boldsymbol{u}, \boldsymbol{v}\right] \left[\begin{matrix}
    \cos(t) \\ -\sin(t)
\end{matrix}\right] =\vcentcolon M \cdot \boldsymbol{x}(t)
$$

The matrix $M \vcentcolon= [\boldsymbol{u}, \boldsymbol{v}]$ has the singular value decomposition (SVD) $M = U\Sigma V^\mathsf{T}$. Plugging the SVD back into the embedding, we obtain

$$
\mathrm{SW}_{M,\tau}f(t) = U \Sigma (V^\mathsf{T}\boldsymbol{x}).
$$

Since $V$ is a $2\times2$ orthogonal matrix, $V^\mathsf{T}\boldsymbol{\boldsymbol{x}}$ is simply a vector of the form $[\cos(t + \phi); -\sin(t + \phi)]$, $U$ is also orthogonal and has column vectors that are the semi-axes to the ellipse, and $\Sigma$ is the length of the semi-axes.

Before any further calculations, let us introduce the following identity:

$$
\begin{align}
    \sum_{k=0}^{M} \cos(t + k\tau) &= \mathbf{Re}\left\{\sum_{k=0}^{M} \mathrm{e}^{\mathrm{i}(t + k\tau)}\right\} \notag\\
    &= \mathbf{Re}\left\{\mathrm{e}^{\mathrm{i}t} \frac{\mathrm{e}^{\mathrm{i}(M+1)\tau} - 1}{\mathrm{e}^{\mathrm{i}\tau} - 1}\right\} \notag\\
    &= \mathbf{Re}\left\{\mathrm{e}^{\mathrm{i}\left(t + (M+1)\tau/2 - \tau/2\right)} \frac{\sin\left((M+1)\tau/2\right)}{\sin\left(\tau/2\right)}\right\} \notag\\
    &= \frac{\sin\left(\frac{M+1}{2}\tau\right)}{\sin\left(\frac{1}{2}\tau\right)} \cos\left(t + \frac{M}{2}\tau\right).
\end{align}
$$

By standard procedures to SVD, we first consider the eigenvalue decomposition to $M^\mathsf{T}M$:

$$
\begin{align*}
    M^\mathsf{T}M &= \left[\begin{matrix}
        \boldsymbol{u}^\mathsf{T} \boldsymbol{u} & \boldsymbol{u}^\mathsf{T} \boldsymbol{v} \\
        \boldsymbol{v}^\mathsf{T} \boldsymbol{u} & \boldsymbol{v}^\mathsf{T} \boldsymbol{v}
    \end{matrix}\right] = V \Sigma^\mathsf{T} \Sigma V^\mathsf{T},
\end{align*}
$$

where by applying the identity above we can obtain

$$
\begin{align*}
    \boldsymbol{u}^\mathsf{T} \boldsymbol{u} &= \sum_{k=0}^{M} \cos^2(k\tau) = \sum_{k=0}^{M} \left(\frac{1}{2} + \frac{1}{2}\cos(2k\tau)\right) = \frac{M+1}{2} + \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)} \cos\left(M\tau\right), \\

    \boldsymbol{v}^\mathsf{T} \boldsymbol{v} &= \sum_{k=0}^{M} \sin^2(k\tau) = \sum_{k=0}^{M} \left(\frac{1}{2} - \frac{1}{2}\cos(2k\tau)\right) = \frac{M+1}{2} - \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)} \cos\left(M\tau\right), \\

    \boldsymbol{u}^\mathsf{T} \boldsymbol{v} &= \sum_{k=0}^{M} \cos(k\tau) \sin(k\tau) = \sum_{k=0}^{M} \frac{1}{2}\sin(2k\tau) = \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)} \sin\left(M\tau\right).
\end{align*}
$$

Thus, by restricting $\Sigma$ to be $2\times 2$, we have

$$
\begin{align}
    &M^\mathsf{T}M = \frac{M+1}{2}I + \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)} \left[\begin{matrix}
        \cos(M\tau) & \sin(M\tau) \\ \sin(M\tau) & -\cos(M\tau)
    \end{matrix}\right], \notag \\

    &\Rightarrow \begin{dcases}
        \Sigma &= \left[\begin{matrix}
            \sqrt{\frac{M+1}{2} + \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)}} & 0 \\
            0 & \sqrt{\frac{M+1}{2} - \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)}}
        \end{matrix}\right] = \left[\begin{matrix}
            \sigma_+ & 0 \\ 0 & \sigma_-
        \end{matrix}\right]; \\

        V &= \left[\begin{matrix}
            \cos\left(\frac{M}{2}\tau\right) & -\sin\left(\frac{M}{2}\tau\right) \\
            \sin\left(\frac{M}{2}\tau\right) & \cos\left(\frac{M}{2}\tau\right)
        \end{matrix}\right].
    \end{dcases}
\end{align}
$$

This is easily obtained by noting that the last matrix on the first line is a reflection matrix. Finally, we can deduce the semi-axes $U = [\boldsymbol{u}', \boldsymbol{v}']$:

$$
\begin{align}
    &U = M V \Sigma^{-1} = \left[\begin{matrix}
        \frac{\cos(\frac{M}{2}\tau) \boldsymbol{u} + \sin(\frac{M}{2}\tau) \boldsymbol{v}}{\sigma_+} & \frac{-\sin(\frac{M}{2}\tau) \boldsymbol{u} + \cos(\frac{M}{2}\tau) \boldsymbol{v}}{\sigma_-}
    \end{matrix}\right] \notag \\
    &\Rightarrow \boldsymbol{u}' = \frac{1}{\sigma_+} \left[\begin{matrix}
        \cos(-M\tau/2) \\
        \cos(-(M-2)\tau/2) \\
        \vdots \\
        \cos(M\tau/2)
    \end{matrix}\right] \text{ and } \boldsymbol{v}' = \frac{1}{\sigma_-} \left[\begin{matrix}
        \sin(-M\tau/2) \\
        \sin(-(M-2)\tau/2) \\
        \vdots \\
        \sin(M\tau/2)
    \end{matrix}\right].
\end{align}
$$

It is easily checked that $\boldsymbol{u}'$ and $\boldsymbol{v}'$ are normalized.

### Question 2
> Again consider $f(t) = \cos(t)$. Using the death time of the $H_1$ bar of the Rips filtration of a circle (Adamaszek--Adams [[3]](#references)), predict the longest bar as a function of $M\tau$ and compare with task 2.

From the previous discussion, we know that the geometry of the sliding-window embedding of $f(t) = \cos(t)$ is simply an ellipse in $\mathbb{R}^{M+1}$.

To reiterate, the ellipse has semi-axes of length

$$
\sigma_+ = \sqrt{\frac{M+1}{2} + \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)}} \text{ and } \sigma_- = \sqrt{\frac{M+1}{2} - \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)}},
$$

respectively. They are of the same length when $(M+1)\tau \equiv 0\mod\pi$, say, $\tau = 2\pi/(M+1)$.

Adamaszek--Adams [[3]](#references) showed that the homotopy of the Vietoris--Ripse complex of $S^1$ is

$$
\begin{equation}
    \mathrm{VR}_{<}(S^1;\overline{r}) \simeq S^{2\ell + 1} : \frac{\ell}{2\ell+1} < \overline{r} \le \frac{\ell + 1}{2 (\ell + 1) + 1} \text{ for some $\ell \in \mathbb{N}_0$},
\end{equation}
$$

where $\overline{r}$ is with respect to the circle's intrinsic metric with the circumference being $1$. Taking $\ell = 0$, we see that the one-dimensional homology has a lifetime of $r \in [0,1/3)$. Taking an extrinsic view of $S^1 \hookrightarrow \mathbb{R}^2$, where the circle has radius $R$, we have that the bar of $H_1$ being

$$
\begin{equation}
    P\!H_1\left(\mathrm{VR}_{<}(S^1;r)\right) = \left\{\left[0,2R\sin\frac{\pi}{3}\right)\right\} = \left\{\left[0,\sqrt{3}R\right)\right\}.
\end{equation}
$$

Let $E$ be an ellipse with semi-major and semi-minor axes of length $A$ and $B$, respectively. Adamaszek--Adams--Reddy [[4]](#references) show that if the ellipse is of small eccentricity, viz.,

$$
\begin{equation}
    1 < \frac{A}{B} \le \sqrt{2},
\end{equation}
$$

then we have the homotopy euivalence

$$
\begin{equation}
    \mathrm{VR}_{<}(E;r) \simeq \begin{dcases}
        S^1, &0 < r < r_1; \\
        S^2, &r_1 < r < r_2,
    \end{dcases}
\end{equation}
$$

where

$$
\begin{equation}
    r_1 = \frac{4\sqrt{3} AB^2}{A^2 + 3B^2} \text{ and } r_2 = \frac{4\sqrt{3} A^2B}{3A^2 + B^2}.
\end{equation}
$$

The metric is with respect to $\mathbb{R}^2$. Therefore, the bar of $H_1$ of an ellipse $E_{M,\tau}$ with semi-axes $\sigma_+$ and $\sigma_-$ parameterized by $M$ and $\tau$ is

$$
\begin{equation}
    P\!H_1\left(\mathrm{VR}_{<}(E_{M,\tau};r)\right) = \left\{\left[0,r_1\right)\right\} = \left\{\left[0,\frac{4\sqrt{3} AB^2}{A^2 + 3B^2}\right)\right\},
\end{equation}
$$

where we $A = \max\{\sigma_+,\sigma_-\}$ and $B = \min\{\sigma_+,\sigma_-\}$. Note that we can also represent it as

$$
\begin{equation}
    P\!H_1\left(\mathrm{VR}_{<}(E_{M,\tau};r)\right) = \left\{\left[0,\min\left\{\frac{4\sqrt{3} \sigma_+ \sigma_-^2}{\sigma_+^2 + 3\sigma_-^2}, \frac{4\sqrt{3} \sigma_- \sigma_+^2}{\sigma_-^2 + 3\sigma_+^2}\right\}\right)\right\}.
\end{equation}
$$

The case for the circle is simply a special case of the ellipse where $(M+1)\tau \equiv 0 \mod \pi$ and setting the radius to $R = \sqrt{(M+1)/2}$.

<p align="center">
    <img
    src='./figures/H1_ellipse.png'
    alt='image'>
    <figcaption>Figure: The birth and death time of the one-dimensional homology of Vietoris--Rips complex of an ellipse with M = 14.</figcaption>
</p>

See the figure above, where we plot the birth and death time of $H_1$ for $\mathrm{SW}_{M,\tau} f(t)$ against $\tau$ while fixing $M=14$. The red dots stand for the experimental values of the birth and death times for each $\tau$.

The vertical lines mark the $\tau$'s that result in a cicular embedding, which are $\tau = 0.5\tau_\star$, $\tau_\star$, $1.5\tau_\star$, and etc., where $\tau_\star = 2\pi/(M+1)$.

Theoretically, we would expect the birth time to be $0$ and the death time to be $\sqrt{(M+1)/2}\sqrt{3}$ when the embeddings are circles. However, this is not what we observed. This is due to the fact that our sliding-window embedding only has a finite $N$ amount of points.

Let us take a detour and discuss the effects of finite-$N$.

The simulations are performed by replacing $E_{M,\tau}$ by a uniformly sampled (in $t$) set $X_N \subset E_{M,\tau}$ with size $N=200$. The topology that we comput the homology over is in fact

$$
\mathrm{VR}_{<}\left(X_N;r\right).
$$

Luckily, as $N\rightarrow\infty$, the result of $X_N$ should converge to that of $E_{M,\tau}$ by stability [[2]](#references).

- Finite-$N$ birth time:
    
    When the embeddings are elliptic, the birth time of $H_1$ for finite $N$ is the distance $r$ such that $X_N$ is connected. The largest spacing between two points occurs at the semi minor-axis of the ellipse, where the spacing has a simple heuristic approximation
    
    $$
    b = A \cdot 2\sin\left(\frac{\pi}{N}\right).
    $$
    
    This is the theoretical value of the birth time for finite $N$ that is plotted as the solid blue curve on the left of the top figure. It is indeed a good fit to the experimental values.

- Finite-$N$ death time:

    First, according to our previous discussion, the death time for the ellipse should be $r_1 = 4\sqrt{3}AB^2/(A^2+3B^2)$, which is plotted as the blue solid curve "Infinite-$N$ theoretical death time" in the right figure.

    This curve is a good fit, nevertheless, there are still plenty of outliers that has death time strictly greater than what is given by the curve. Although a strict upper bound to these death times cannot be given for all $\tau$'s, there are readily closed form solution for $\tau$'s being half-integer multiples of $\tau_\star$.

    For the case of circular embeddings of radius $R$, the homotopy of the finite sample is given by [[5]](#references) [[6]](#references):
    
    $$
    \begin{equation}
        \mathrm{VR}_{<}\left(X_N;r\right) \simeq S^{2\ell + 1} : \frac{\ell}{2\ell + 1} < \frac{a}{N} \le \frac{\ell + 1}{2(\ell + 1) + 1} \text{ for some $\ell \in \mathbb{N}_0$},
    \end{equation}
    $$
    
    where two points are connected if they are at most $a$ steps away on the circle, and it relates to the Euclidean distance of $r$ by
    
    $$
    \begin{equation}
        r = 2R\sin\left(\frac{\pi a}{N}\right)
    \end{equation}
    $$
    
    Thus, numerically, we have that the bar of $H_1$ of a uniformly and finitely sampled $S^1$ being
    
    $$
    \begin{equation}
        P\!H_1\left(\mathrm{VR}_{<}\left(X_N;r\right)\right) = \left\{\sqrt{\frac{M+1}{2}} \left[2\sin\left(\frac{\pi}{N}\right), 2\sin\left(\frac{\pi\left\lceil N/3\right\rceil}{N}\right)\right)\right\}.
    \end{equation}
    $$
    
    Due to the ceiling function, the death time actually exceeds $\sqrt{3}R$ by a bit, this is shown by the two green dashed lines in the right figure above. This justifies our default value of $N = 200$, so that the death time is the largest at $\tau = \tau_\star$.
    
Note that as we have expected, the one-dimensional homology of the Vietoris--Rips complex of $X_N$ converges to that of $S^1$ as $N\rightarrow \infty$.

Finally, remember that the embedding we consider here is $\mathrm{SW}_{M,\tau}$, not $\mathcal{E}_{M,\tau}$ as we have yet included the mean-centering and normalization. These discussions and the relation between the periodicity score and the parameters are discussed in the [next section](#core-tasks).

### Question 3
> Explain why a trigonometric polynomial of degree $L$ embeds into a subspace of dimension at most $2L$.

A trigonometric polynomial of degree $L$ is of the form

$$
\begin{equation}
    f(t) = \sum_{n=0}^{L} a_n \cos(nt) + b_n \sin(nt).
\end{equation}
$$

The naming of this finite Fourier series as a polynomial of degree $L$ is by the fact that both $\cos(nt)$ and $\sin(nt)$ can be written as a degree $n$ polynomial in $\cos(t)$ and $\sin(t)$.

By the linearity of $\mathrm{SW}_{M,\tau}$, the sliding-window embedding is easily calculated to be

$$
\begin{equation}
    \mathrm{SW}_{M,\tau} f(t) = \sum_{n=0}^{L} \cos(nt) \left(a_n \boldsymbol{u}_n + b_n \boldsymbol{v}_n\right) + \sin(nt) \left(b_n \boldsymbol{u}_n - a_n \boldsymbol{v}_n\right),
\end{equation}
$$

where

$$
\begin{equation}
    \boldsymbol{u}_n = \left[\begin{matrix}
        1 \\ \cos(n\tau) \\ \cdots \\ \cos(Mn\tau)
    \end{matrix}\right], \text{ and }
    \boldsymbol{v}_n = \left[\begin{matrix}
        0 \\ \sin(n\tau) \\ \cdots \\ \sin(Mn\tau)
    \end{matrix}\right].
\end{equation}
$$

The vector $\boldsymbol{u}_0$ and $\{\boldsymbol{u}_n,\boldsymbol{v}_n\}_{n=1}^{L}$ are the basis to the embedding. $\boldsymbol{u}_0$ has a fixed length over $t$, hence the space the embedding actually occupies is an affine subspace whose basis are $\{\boldsymbol{u}_n,\boldsymbol{v}_n\}_{n=1}^{L}$.

It is immediate to see that this subspace has dimension at most $2L$. The next question will be when is the dimension exactly $2L$? And when will these vectors be mutually orthogonal? Let us invoke the results from [[2, Proposition 5.1, 5.2, 5.5]](#references):
- Let $M\tau < 2\pi$, these $2L+1$ vectors are linearly independent if and only if $M \ge 2L$.
- The vectors $a_n\boldsymbol{u}_n + b_n \boldsymbol{v}_n$ and $b_n \boldsymbol{u}_n - a_n\boldsymbol{v}_n$ are mutually orthogonal for all $a_n$, $b_n$ if and only if $n(M+1)\tau \equiv 0 \mod\pi$.
- For $f(x) = f(x + 2\pi/L)$, i.e., its Fourier components has angular frequency being multiples of $L$, the vectors $\boldsymbol{1}$, $\{\boldsymbol{u}_n,\boldsymbol{v}_n\}$ and $\{\boldsymbol{u}_m,\boldsymbol{v}_m\}$ are orthogonal to each other and have lengths $\sqrt{M+1}$ (for $\boldsymbol{1}$ and $\sqrt{(M+1)/2}$ (for the rest) if and only if $L(M+1)\tau \equiv 0 \mod 2\pi$.

Refer to the [appendix](#orthogonal-condition-for-bases-of-the-embedding-of-trigonometric-polynomials) for the details.

We call such a function that satisfies $f(x) = f(x + 2\pi / L)$ as ***$\boldsymbol{L}$-periodic***, which are of the form

$$
f(t) = \sum_{n = 0}^{N} a_n\cos(nLt) + b_n\sin(nLt).
$$

Using the results above, the optimal time delays can be easily deduced to be integer multiples of

$$
\begin{equation}
    \tau_\star \vcentcolon= \frac{2\pi}{L(M+1)},
\end{equation}
$$

where the sliding-window embedding is simply a periodic curve over the $2L$-torus, and the basis vectors $\{\boldsymbol{u}_n,\boldsymbol{v}_n\}_{n=1}^{L}$ are all mutually orthogonal with equal lengths $\sqrt{(M+1)/2}$.

## Core Tasks

### Task 1
> Implement the embedding (or use giotto-tda’s **SlidingWindow**), together with the point-wise centering and normalization of Perea--Harer. Compute Rips persistence with ripser and define a periodicity score in $[0,1]$ from the longest $H_1$ bar, as in SW1PerS.

See the implementation in ``figures.ipynb`` and the section "[Code Implementation and Reproducibility](#code-implementation-and-reproducibility)" for a list of all the functions defined for the implementation of the embedding and the SW1PerS algorithm.

Here we emphasize on the definition of the periodicity score. In the SW1PerS algorithm [[1]](#references), the periodicity score is defined as

$$
\begin{equation*}
    ps \vcentcolon= 1 - \frac{d^2 - b^2}{3} \in [0,1],
\end{equation*}
$$

while the work by Perea--Harer [[2]](#references) defined it as

$$
\begin{equation*}
    ps \vcentcolon= \frac{d - b}{\sqrt{3}} \in [0,1].
\end{equation*}
$$

Which one is better? In brief, we choose the latter definition as it is strictly between $0$ and $1$, and that it gives a cleaner score plot as we will see later.

Why the division over $\sqrt{3}$ for the latter? This definition is under the implication that the birth ($b$) and death ($d$) time of the one-dimensional homology of the embedding is within $[0,\sqrt{3})$. This assumption is only valid when the sampling count $N$ goes to infinity, nevertheless, the lifetime of the $H_1$ bars are still within $\sqrt{3}$.

As we have shown in [question 2](#question-2), the one-dimensional bar for $S^1$ is actually (assuming $R=1$):

$$
\begin{equation*}
    \left[2\sin\left(\frac{\pi}{N}\right), 2\sin\left(\frac{\pi\left\lceil N/3\right\rceil}{N}\right)\right).
\end{equation*}
$$

The length of this interval is strictly smaller than $\sqrt{3}$ for any finite $N$.

This result is for the time series being a single pure tone harmonic, and that we are working only with the sliding-window embedding directly, without point-wise mean-centering and normalization.

When mean-centering and normalization are applied, the results get really messy unless $\tau = \tau_\star$ (more details in the [appendix](#mean-centering-and-normalization-of-pure-tone)). Let us take a look at the simulation results of applying mean-centering in the figure below. We are again working with a pure tone signal $f(t) = \cos(t)$.

<p align="center">
    <img
    src='./figures/H1_ellipse_centered.png'
    alt='image'>
    <figcaption>Figure: The birth and death time of the one-dimensional homology of Vietoris--Rips complex of a mean-centered ellipse with M = 14.</figcaption>
</p>

When normalization is applied:

<p align="center">
    <img
    src='./figures/H1_ellipse_centered_normalized.png'
    alt='image'>
    <figcaption>Figure: The birth and death time of the one-dimensional homology of Vietoris--Rips complex of a mean-centered and normalized ellipse with M = 14.</figcaption>
</p>

From the figures above, we see that the birth and death time at $\tau_\star$ still holds for mean-centered and normalized embeddings of a pure tone signal. We choose $N = 200$ so that the maximum one-dimensional bar has the longest lifetime at $\tau = \tau_\star$. As a consequence, the periodicity score defined in this project is chosen to be

$$
\begin{equation*}
    ps \vcentcolon= \frac{d-b}{\sqrt{3}}.
\end{equation*}
$$

The score $(d-b)/\sqrt{3}$ of a pure tone with period $L=1$ is as below:

<p align="center">
    <img
    src='./figures/score_ellipse_centered_normalized.png'
    alt='image'>
    <figcaption>Figure: The periodicity score of a pure tone.</figcaption>
</p>

The SW1PerS score $1 - (d^2-b^2)/3$ of a pure tone with period $L=1$ is as below:

<p align="center">
    <img
    src='./figures/score_ellipse_centered_normalized_altType.png'
    alt='image'>
    <figcaption>Figure: The SW1PerS periodicity score of a pure tone.</figcaption>
</p>

The periodicity score defined suits the task of detecting the periodicity of pure tones well.

### Task 2
> For trigonometric polynomials, scan $M$ and $\tau$ and plot the score as a function of the window length. Compare the best window with the Perea--Harer prediction.

Here we consider a trigonometric polynomial of the form

$$
f(t) = a_0 + \sum_{\substack{n = 1\\ n\equiv0\mod L}}^{L_{\max}} a_n\cos(nt) + b_n\sin(nt),
$$

with $L_{\max} = 6$ and $L = 2$. From the theory we have established in [question 3](#question-3) of [*Theory Questions*](#theory-questions), we have to set $M \ge 2 L_{\max} = 12$. Thus, $M = 14$ is again chosen by default. The function itself is as below:

<p align="center">
    <img
    src='./figures/trig-polynomial.png'
    alt='image'>
    <figcaption>Figure: A trigonometric polynomial.</figcaption>
</p>

Considering $f$ being $L$-periodic, when mean-centering is applied, the mean

$$
\begin{equation*}
    \frac{1}{M+1} \left\langle \mathrm{SW}_{M,\tau}f(t) , \boldsymbol{1}\right\rangle \boldsymbol{1}
\end{equation*}
$$

is removed from the signal. The mean is a constant in $t$ if and only if $\boldsymbol{1}$ is orthogonal to $\{\boldsymbol{u}_n,\boldsymbol{v}_n\}_{n=1}^{L}$, which occurs when $\tau$ is a multiple of $\tau_\star$.


Its birth and death times for the mean-centered and normalized point cloud are:

<p align="center">
    <img
    src='./figures/H1_trig-polynomial_centered_normalized.png'
    alt='image'>
    <figcaption>Figure: Birth and death times of the one-dimensional homology of a trigonometric polynomial.</figcaption>
</p>

Correspondingly, we can organize the information into its periodicity score:

<p align="center">
    <img
    src='./figures/score_trig-polynomial_centered_normalized.png'
    alt='image'>
    <figcaption>Figure: The SW1PerS periodicity score of a pure tone.</figcaption>
</p>

The curve above is graphed against the window size

$$
\begin{equation}
    w \vcentcolon = M\tau.
\end{equation}
$$

With the parameters given, one can run the same experiment multiple times and see that certain properties seem to be fairly *often* across parameters:
- The birth time is at a local minimum when the window (time delay) is optimal. Its value can be explicitly computed (see discussion in [appendix](#birth-time-of-trigonometic-polynomial)).
- The periodicity score has a peak at the optimal window.
- The periodicity score may not be the largest at the optimal window.
- The periodicity score seems to be the largest at the optimal window if the death time does not increase for small $\tau$.

However, no exact statement to the periodicit score can be obtained.

### Task 3
> Robustness: add Gaussian noise of increasing size. Compare the persistence score with a periodogram peak as a detector, on sinusoids and on non-sinusoidal periodic shapes (square or sawtooth waves). Relate the observed degradation to the stability theorem.

The data model we consider here are a sinusoid and a square wave both having degree $L = 2$. The noises are point-wise iid Gaussian noise with noise level $\sigma$. The two functions are plotted as below:

<p align="center">
    <img
    src='./figures/noisy-signal.png'
    alt='image'>
    <figcaption>Figure: Noisy sinusoid and square wave with degree 2.</figcaption>
</p>

A periodogram is defined as the magnitude-sqaure of the Fourier transform of a signal. For example, if we consider the square wave with noise level $\sigma = 1$, its periodogram is as the figure below.

<p align="center">
    <img
    src='./figures/periodogram.png'
    alt='image'>
    <figcaption>Figure: Periodogram of noisy square wave.</figcaption>
</p>

We can use the periodogram as a detector for the optimal $L$, i.e., it helps us find the fundamental frequency of a signal. In real life, most signals have a decaying spectrum, thus the largest peak is often the fundamental frequency $L$.

One can expect that if the fundamental frequency found is correct, then the periodicity score should degrade as an artifact of the increasing noise level. Since our periodicity score is defined proportionally to the lifetime of the one-dimensional persistent homology, we can bound the degradation.

From the stability of persistence diagrams, we know that

$$
\frac{\sqrt{3}}{2} \left|ps(X) - ps(Y)\right| \le d_{\mathrm{B}}(P\!H_1(X) - P\!H_1(Y)) \le 2 d_{\mathrm{H}}(X,Y),
$$

where $X$ and $Y$ are two point clouds, $d_{\mathrm{B}} is the bottleneck distance betweem two persistence diagrams, and $d_{\mathrm{H}}$ is the Hausdorff distance between two spaces. Suppose $X$ is the noiseless embedding, and $Y$ is the noisy embedding. The additive Gaussian noise with noise level (standard deviation) $\sigma$ changes the sliding-window embedding by an error vector $\boldsymbol{e} \in \mathbb{R}^{M+1}$, where each entry is $\mathcal{N}(0,\sigma^2)$. The centering is non-expansive, but reduces the degrees of freedom of the error: the norm-square of the error follows $\|\widetilde{e}\|^2 \sim \sigma^2\chi^2_M$. The normalization is about:

$$
\left\|\frac{\boldsymbol{x}}{\|\boldsymbol{x}\|} - \frac{\boldsymbol{x} + \widetilde{e}}{\|\boldsymbol{x} + \widetilde{e}\|}\right\| \le \frac{1}{\sqrt{(M + 1) / 2}} \|\widetilde{e}\| \lesssim \sqrt{2}\sigma\sqrt{\frac{M}{M+1}}.
$$

Hence, we can bound the Hausdorff distance by

$$
\begin{equation*}
    d_{\mathrm{H}}(X,Y) \lesssim \sqrt{2}\sigma\sqrt{\frac{M}{M+1}},
\end{equation*}
$$

and the deviation in periodicity score is

$$
\begin{equation*}
    \left|ps(X) - ps(Y)\right| \lesssim \frac{4\sqrt{2}\sigma}{\sqrt{3}}\sqrt{\frac{M}{M+1}},
\end{equation*}
$$

Using the detected $L$ as a basis, we can compute its corresponding periodicity score $ps=(d-b)/\sqrt{3}$.

<p align="center">
    <img
    src='./figures/score_noisy-sinusoid.png'
    alt='image'>
    <figcaption>Figure: Score of noisy sinusoid.</figcaption>
</p>

<p align="center">
    <img
    src='./figures/score_noisy-square-wave.png'
    alt='image'>
    <figcaption>Figure: Score of noisy square wave.</figcaption>
</p>


### Task 4
> Quasi-periodicity: for $\cos(t) + \cos⁡(\alpha t)$, find parameters at which the torus is visible (two $H_1$ bars, one $H_2$ bar). How long a signal and how large an $M$ do you need?

Our case of a sum of two incommensurate harmonics is a special case of the more general results in Perea (2016) [[7]](#references) and Gakhar--Perea (2024) [[8]](#references). We especially follow [[8, Section 5]](#references) in our discussion below.

The adapted statement of their results is: If $M \ge 1$ and $0 < \tau \le 2\pi/\max(1,\alpha)$, then the sliding-window point cloud is dense in a space homeomorphic to $\mathbb{T}^2$. For simplicity, let us consider $\alpha > 1$.

The sliding-window embedding can be expanded as

$$
\mathrm{SW}_{M,\tau}f(t) = \cos(t)\boldsymbol{u}_1 - \sin(t)\boldsymbol{v}_1 + \cos(\alpha t)\boldsymbol{u}_{\alpha} - \sin(\alpha t)\boldsymbol{u}_{\alpha}.
$$

The two planes of rotation $\mathrm{span}\{\boldsymbol{u}_1, \boldsymbol{v}_1\}$ and $\mathrm{span}\{\boldsymbol{u}_\alpha, \boldsymbol{v}_\alpha\}$ are ***maximally perpendicular*** if $M(\alpha - 1)\tau$ is as close to an integer multiple of $2\pi$ as possible, while $(\alpha-1)\tau \not\in 2\pi \mathbb{N}$ should avoid resonance.

As for the choice of $M$, we follow what is suggested in [[8, Section 5]](#references): For two incommensurate frequencies, we should choose $M = 4$, matching the support of the Fourier transform of $f$. This choice is robust in practice.

For example, let $\alpha = \sqrt{2}$ and $M = 4$. Fix a total signal length, say $T = 400$. Then we plot the top persistences as a function of $\tau$. From this, we can choose the best $\tau$ for analysis.

<p align="center">
    <img
    src='./figures/quasi_periodic_optimal_tau.png'
    alt='image'>
    <figcaption>Figure: Top persistences change with time delay.</figcaption>
</p>

For example, a good choice of time delay will $\tau = 5.68$, where we can have two clear one-dimensional and one two-dimensional homologies. See the figure below, on the left is a projection of the embedding onto $\mathbb{R}^3$, on the right is the persistence diagram.

<p align="center">
    <img
    src='./figures/quasi_periodic.png'
    alt='image'>
    <figcaption>Figure: A successful toroidal embedding of a quasi-periodic signal.</figcaption>
</p>

The persistent homologies in the figure above are

$$
P\!H_1 = \left\{[0.7276, 2.7848), [0.7522, 2.7230)\right\} \text{ and } P\!H_2 = \left\{[1.1983, 2.8604)\right\}.
$$

If $\tau$ is chosen poorly, say $\tau = 15$, then we have

<p align="center">
    <img
    src='./figures/quasi_periodic_fail.png'
    alt='image'>
    <figcaption>Figure: A failed embedding of a quasi-periodic signal.</figcaption>
</p>

In Gakhar--Perea (2024) [[8]](#references), they defined a function of $\tau$ that measures the mutual perpendicular-ness of the basis vectors. This fascilitates the finding of the optimal $\tau$.

### Task 5
> Real data: estimate the period of the sunspot cycle and track the score in rolling windows. For the ECG, compute the score on windows of a few seconds and compare with the arrhythmia annotations.

Having enough fun with synthetic data, let us shift our gaze and see the effectiveness of the sliding-window embedding on real data.

First, let us take a look at the yearly sunspot count from the year 1700 to 2025 (Gregorian calendar) from [SILSO](https://www.sidc.be/SILSO/datafiles) [[9]](#references). The time series is shown in the figure below.

We analyze the periodicity of this time series by consider a windows of lengths $100$ years and stride of $5$ years. Within each window, we first use the periodogram to find the dominant frequency. Then, we calculated the corresponding periodicity score ($ps = (d-b)/\sqrt{3}$).

The results are as below.

<p align="center">
    <img
    src='./figures/sunspot_periodicity.png'
    alt='image'>
    <figcaption>Figure: Periodicity of yearly sunspot count from 1700 to 2025.</figcaption>
</p>

One can see from the periodicity scores that with high confidence, the period of sunspots are about $10$ to $11$ years. Furthermore, this example also shows the advantages of using the SW1PerS algorithm:
- The sunspot signals has a low frequency oscillating trend in the background, which is way beyond the scale of the window length of $100$ years. The mean-centering of SW1Pers removes this trend effectively.
- The amplitude of each period may be different. The normalization helps the method be agnostic to amplitude changes.

Next, let us consider the ECG recordings from the [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) [[10]](#references). Specifically, we consider the record labeled "100" as our test signal, with a time span of $30$ seconds. The sampling frequency is $360$ Hz.

The period of the signal is approximately $0.8$ seconds. Hence, we use a window of length $1.6$ seconds and a stride of one-fifth of the window length. Within each window, we compute the periodicity score to $L = 2$ with $M = 3$. The resulting score is the top figure below, we marked the time with the minimum periodicity score by a dashed vertical line.

For the bottom figure below, the solid curve is the ECG signal, the annotated time at $t = 5.678$ second for an arrythmic heart beat is also marked. Notice how close it is to the detected anomaly time point from minimum periodicity score.

<p align="center">
    <img
    src='./figures/ECG_periodicity.png'
    alt='image'>
    <figcaption>Figure: Periodicity of ECG signal with anomaly marked.</figcaption>
</p>

A natural application of the periodicity score is to define a threshold for detection of anomalies in ECG signals. Just like what we have done above.

## Extensions

> *Circular coordinates*. Recover a phase for each window with persistent cohomology (the dreimac package), and use it to align beats or cycles.

Here we use persistent cohomology to give the sliding-window point cloud a circular coordinate [[11]](#references), [[12]](#references). In brief, cohmologies are dual to homologies, a ***cocycle*** in the cohomology maps a cycle (along with its equivalence class under the homology) to the field. 

To be more specific, a cochain $C^k$ is defined as

$$
\begin{equation}
    C^k = \mathrm{Hom}(C_k,\mathbb{Z}).
\end{equation}
$$

The differential operator $\delta_k: C^k \rightarrow C^{k+1}$ between cochains is defined as $\delta_k\alpha(c) = \alpha(\partial_{k+1} c)$ for any $\alpha \in C^k$ and $c \in C_{k+1}$. Since $\partial^2=0$, we have $\delta^2 = 0$, and the $k$-dimensional cohomology is defined as

$$
\begin{equation}
    H^k \vcentcolon= \mathrm{ker}(\delta_k) / \mathrm{im}(\delta_{k-1}).
\end{equation}
$$

For our task here, we consider the one-dimensional cohomology, denoted as $H^1$. A $1$-cocycle $\alpha \in H^1$ is a map $\alpha:H_1\rightarrow \mathbb{Z}$ that assigns a winding number around each cycle.

The DREiMac package does exactly that: Given a point cloud $X$, the function ``CircularCoords`` returns the preimage of $\alpha: X \rightarrow S^1$, where $\alpha$ is a dominant persistent cohomology. The preimage assigns each point in the point cloud $X$ a phase in $[0,1)$. Applying it to our mean-centered and normalized sliding-window point cloud, this allows for the assignment of a phase to every window. We will be able to know when the time series passes through a beat.

Take the following signal with beat as an example: $f(t) = \sin(2t - 2) + \cos(\sqrt{5}t)$. 

<p align="center">
    <img
    src='./figures/beat_signal.png'
    alt='image'>
    <figcaption>Figure: A sum of two sinusoids with beats.</figcaption>
</p>

With window width $25$ time units and $M = 5$, the corresponding mean-centered and normalized sliding-window point cloud and its persistent homologies are

<p align="center">
    <img
    src='./figures/beat_persistence.png'
    alt='image'>
    <figcaption>Figure: Embedding and persistent homology of a sum of two sinusoids with beats.</figcaption>
</p>

Associated with this point cloud, we can also obtain its persistent cohomology as below.

<p align="center">
    <img
    src='./figures/beat_persistence_cohomology.png'
    alt='image'>
    <figcaption>Figure: Persistent cohomology of a sum of two sinusoids with beats.</figcaption>
</p>

This has two dominant one-dimensional cohomologies, they in fact correspond to the phases of $\theta_1(t) = 2t/2\pi$ and $\theta_2(t) = \sqrt{5}t/2\pi$.

Thus, we can assign a phase to each point of the point cloud a phase of $\theta_2 - \theta_1$.

<p align="center">
    <img
    src='./figures/beat_align.png'
    alt='image'>
    <figcaption>Figure: Using cohomology to align beats.</figcaption>
</p>

In the top figures, the left one maps the window start times $t$ to their phase $\theta_2 - \theta_1$, whose unit is given in the number of turns from $t = 0$. When the phase passes an integer, we count this as the time series' passing through a beat.

The center figure above colors all points of the same beat in a single color, with the vertical axes being the height of the time series at the given time. The envelope drawn is the curve $\pm 2\cos((\sqrt{5}-2)t/2 + (\pi/2+2)/2)$.

The right figure above maps every beat independently and see how they align. Indeed, the phases of each beat should trace a complete envelope.

Our next example is to apply beat alignment to the ECG data again, but within a time span of $t = 0 \sim 10$ seconds and with a sampling frequency of $45$ Hz.

<p align="center">
    <img
    src='./figures/ECG_beats.png'
    alt='image'>
    <figcaption>Figure: An ECG signal.</figcaption>
</p>

Choosing a window of width $0.25$ seconds and $M = 11$, the mean-centered and normalized sliding-window embedding and its persistent homology is as below.

<p align="center">
    <img
    src='./figures/ECG_persistence.png'
    alt='image'>
    <figcaption>Figure: Embedding and persistent homology of an ECG signal.</figcaption>
</p>

Correspondingly, the persistent cohomology is as below.

<p align="center">
    <img
    src='./figures/ECG_persistence_cohomology.png'
    alt='image'>
    <figcaption>Figure: Persistent homology of an ECG signal.</figcaption>
</p>

The left figure below again plots the phase as a function of time. The middle figure below shows that the turns derived from cohmology correctly segments the signal into different beats. The right figure below aligns these beats together.

<p align="center">
    <img
    src='./figures/ECG_beat_align.png'
    alt='image'>
    <figcaption>Figure: Using cohomology to align beats of an ECG signal.</figcaption>
</p>

<!-- > 2. *Classification*. Build persistence-image or landscape features from ECG windows and train a simple classifier for normal vs abnormal beats. Compare with features that do not use topology.

> 3. *Chaos*. Embed the $x$-coordinate of the Lorenz system and discuss what persistence can and cannot say about a chaotic attractor. -->

## Conclusions

In this project, we have seen how the sliding-window embedding can be used to embed a time series in a high dimensional space, allowing for periodicity detection and beat alignment in a shape-agnostic fashion. This serves as a fundamental but clear and clean real-world engineering application of topological data analysis in signal processing, utilizing major notions such as Taken's embedding theorem and persistent homologies.

The possibilities of the sliding-window embedding exceeds more than what was covered --- for example, the other two extension problems that wasn't in this report. It is indeed a fun project to work on.

## References
[1]: J. A. Perea, A. Deckard, S. B. Haase, and J. Harer. SW1PerS: Sliding windows and 1-persistence scoring; discovering periodicity in gene expression time series data. *BMC Bioinformatics*, vol. 16, 257, 2015.

[2]: J. A. Perea and J. Harer. Sliding windows and persistence: An application of topological methods to signal analysis. *Foundations of Computational Mathematics*, 15(3), p. 799–838, 2015.

[3]: M. Adamaszek and H. Adams. The Vietoris–Rips complexes of a circle. *Pacific Journal of Mathematics* 290(1):1–40, 2017.

[4]: M. Adamaszek, M., H. Adams, and S. Reddy. On Vietoris–Rips complexes of ellipses. *Journal of Topology and Analysis*, 11(3), pp. 661–690, 2019.

[5]: M. Adamaszek. Clique complexes and graph powers. *Israel Journal of Mathematics*, 196(1), p. 295–319, 2013.

[6]: M. Adamaszek, H. Adams, F. Frick, C. Peterson, and C. Previte-Johnson. Nerve complexes of circular arcs. *Discrete & Computational Geometry*, 56(2), 251–273, 2016.

[7]: J. A. Perea. Persistent homology of toroidal sliding window embeddings. *2016 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, Shanghai, China, 2016, pp. 6435-6439.

[8]: H. Gakhar and J. A. Perea. Sliding window persistence of quasiperiodic functions. *J Appl. and Comput. Topology* 8, 55–92, 2024.

[9]: F. Clette and L. Lefèvre. SILSO Sunspot Number V2.0. Published by *WDC SILSO, Royal Observatory of Belgium, Brussels*, 2026. Availabel from: https://doi.org/10.24414/qnza-ac80

[10]: G. Moody, R. Mark. MIT-BIH Arrhythmia Database (version 1.0.0). *PhysioNet*. 2005. RRID:SCR_007345. Available from: https://doi.org/10.13026/C2F305

[11]: V. de Silva, D. Morozov, and M. Vejdemo-Johansson. Persistent Cohomology and Circular Coordinates. *Discrete Comput Geom* 45, 737–759, 2011.

[12]: A. J. Perea. Sparse Circular Coordinates via Principal 
$\mathbb{Z}$-Bundles. In: Baas, N., Carlsson, G., Quick, G., Szymik, M., Thaule, M. (eds) *Topological Data Analysis*. Abel Symposia, vol 15. Springer, Cham. 2020.

## Appendix

### Orthogonal Condition for Bases of the Embedding of Trigonometric Polynomials
The results in [question 3](#question-3) uses the inner products below:

$$
\begin{align*}
    \boldsymbol{u}_n^\mathsf{T} \boldsymbol{u}_m &= \frac{\sin\left((M+1) \frac{n+m}{2} \tau\right)}{2 \sin\left(\frac{n+m}{2} \tau\right)} \cos\left(M \frac{n+m}{2} \tau\right) + \frac{\sin\left((M+1) \frac{n-m}{2} \tau\right)}{2 \sin\left(\frac{n-m}{2} \tau\right)} \cos\left(M \frac{n-m}{2} \tau\right), \\
    \boldsymbol{u}_n^\mathsf{T} \boldsymbol{v}_m &= \frac{\sin\left((M+1) \frac{n+m}{2} \tau\right)}{2 \sin\left(\frac{n+m}{2} \tau\right)} \sin\left(M \frac{n+m}{2} \tau\right) - \frac{\sin\left((M+1) \frac{n-m}{2} \tau\right)}{2 \sin\left(\frac{n-m}{2} \tau\right)} \sin\left(M \frac{n-m}{2} \tau\right), \\
    \boldsymbol{v}_n^\mathsf{T} \boldsymbol{v}_m &= \frac{\sin\left((M+1) \frac{n-m}{2} \tau\right)}{2 \sin\left(\frac{n-m}{2} \tau\right)} \cos\left(M \frac{n-m}{2} \tau\right) - \frac{\sin\left((M+1) \frac{n+m}{2} \tau\right)}{2 \sin\left(\frac{n+m}{2} \tau\right)} \cos\left(M \frac{n+m}{2} \tau\right).
\end{align*}
$$

Suppose the trigonometric polynomial $f$ satisfies $f(x) = f(x + 2\pi/L)$, then we have that $n|L$ and $m|L$. Hence, to let all three inner products be zero, it is sufficient to have $(M+1)L\tau \equiv 0 \mod 2\pi$.

Note that $ML\tau \equiv 0 \mod 2\pi$ also allows the inner products to vanish. However, since what we require is really to have $a_n\boldsymbol{u}_n + b_n \boldsymbol{v}_n$ and $b_n \boldsymbol{u}_n - a_n\boldsymbol{v}_n$ be mutually orthogonal and having the same length for all $a_n$ and $b_n$, $(M+1)L\tau \equiv 0 \mod 2\pi$ is the right choice.

### Mean-Centering and Normalization of Pure Tone

As discussed in [task 1](#task-1), to predict the longest $H_1$ bar, we need to first find the Vietoris--Rips filtration formed from the samples of the normalized and mean-centered sliding-window embedding of $f(t) = \cos(t)$.

The mean of $\boldsymbol{x} = \mathrm{SW}_{M,\tau}f(t)$ is

$$
\begin{align*}
    \overline{\boldsymbol{x}} \vcentcolon= \frac{\boldsymbol{x}^\mathsf{T} \boldsymbol{1}}{M+1} \boldsymbol{1} &= \frac{\boldsymbol{1}}{M+1} \sum_{k=0}^{M} \cos(t + k\tau) \\
    &= \frac{\boldsymbol{1}}{M+1} \frac{\sin\left(\frac{M+1}{2}\tau\right)}{\sin\left(\frac{1}{2}\tau\right)} \cos\left(t + \frac{M}{2}\tau\right).
\end{align*}
$$

The squared norm to the mean-centered sliding-window embedding is

$$
\begin{equation*}
    \left\|\mathcal{C}(\boldsymbol{x})\right\|^2 = \frac{M+1}{2} + \frac{\sin\left((M+1)\tau\right)}{2 \sin\left(\tau\right)} \cos\left(2t + M\tau\right) - \frac{1}{2}\left(\frac{\sin\left(\frac{M+1}{2}\tau\right)}{\sin\left(\frac{1}{2}\tau\right)} \cos\left(t + \frac{M}{2}\tau\right)\right)^2.
\end{equation*}
$$

The two terms above are quite messy. However, notice that if $\tau$ is chosen such that

$$
\begin{equation}
    \tau = \tau_\star \vcentcolon= \frac{2\pi}{M+1} \Rightarrow (M+1)\tau \equiv 0 \mod2\pi,
\end{equation}
$$

the mean reduces to $\overline{\boldsymbol{x}} = \boldsymbol{0}$, and the squared norm reduces to $(M+1)/2$. One can also see that $\tau = \tau_\star$ guarantees $\boldsymbol{u} \perp \boldsymbol{v}$ and $\|\boldsymbol{u}\| = \|\boldsymbol{v}\| = \sqrt{(M+1)/2}$, i.e., $\boldsymbol{u}' = \sqrt{2/(M+1)} \boldsymbol{u}$ and $\boldsymbol{v}' = \sqrt{2/(M+1)} \boldsymbol{v}$.

### Birth Time of Trigonometic Polynomial

Here we dig into more details of what we glossed over in [task 2](#task-2).

Consider $f$ an $L$-periodic function

$$
f(t) = \sum_{\substack{n=0\\ n\equiv0\mod L}}^{L_{\max}} a_n\cos(nt) + b_n\sin(nt).
$$

Its sliding-window embedding at $L(M+1)\tau = 2\pi$ is

$$
\begin{align*}
    \mathrm{SW}_{M,\tau}f(t) &= \sum_{\substack{n=0\\ n\equiv0\mod L}}^{L_{\max}} \cos(nt) \left(a_n \boldsymbol{u}_n + b_n \boldsymbol{v}_n\right) + \sin(nt) \left(b_n \boldsymbol{u}_n - a_n \boldsymbol{v}_n\right) \\
    &= \sum_{\substack{n=0\\ n\equiv0\mod L}}^{L_{\max}} r_n \left(\cos(nt) \boldsymbol{x}_n + \sin(nt) \boldsymbol{y}_n\right),
\end{align*}
$$

with $a_n + \mathrm{i}b_n = r_n\exp(\mathrm{i}\alpha_n)$, the basis $\boldsymbol{x}_n \perp \boldsymbol{y}_n$, and $\|\boldsymbol{x}_n\| = \|\boldsymbol{y}_n\| = \sqrt{(M+1)/2}$.

Let us invoke [[2, Theorem 5.6]](#references) in its full generality: For $f$ being $L$-periodic and $L(M+1)\tau = 2\pi$, there exists an ***orthonormal*** set

$$
\left\{\widetilde{\boldsymbol{x}}_n, \widetilde{\boldsymbol{y}}_n \in \mathbb{R}^{M+1}:1 \le n \le L_{\max}, n\equiv 0 \mod L\right\}
$$

such that

$$
\begin{equation}
    \mathcal{E}_{M,\tau}f(t) = \left(\mathcal{N} \circ \mathcal{C} \circ \mathrm{SW}_{M,\tau}\right) f(t) = \sum_{\substack{n=1\\n\equiv0\mod L}}^{L_{\max}} \widetilde{r}_n \left(\cos(nt) \widetilde{\boldsymbol{x}}_n + \sin(nt) \widetilde{\boldsymbol{y}}_n\right),
\end{equation}
$$

where

$$
\begin{equation}
    \widetilde{r}_n = \frac{r_n}{\sqrt{r_1^2 + r_2^2 + \ldots + r_N^2}}.
\end{equation}
$$

From this parameterization of the point cloud, one can immediately obtain the birth time at $\tau_\star$ with finite sampling $N$ as

$$
\begin{equation}
    b(\tau_\star) = 2\sin\left(\frac{\pi}{N}\right) \sqrt{\sum_{\substack{n=1 \\ n\equiv0\mod L}}^{L_{\max}} \left(n \widetilde{r}_n\right)^2}
\end{equation}
$$

As an example, let us consider $f(t) = \cos(t) - \cos(2t) + \frac{1}{2} \sin(3t)$.

<p align="center">
    <img
    src='./figures/trig-polynomial_2.png'
    alt='image'>
    <figcaption>Figure: A degree 3 trigonometric polynomial of period 1.</figcaption>
</p>

The birth and death times of the one-dimensional homology of its corresponding mean-centered and normalized sliding-window embedding are

<p align="center">
    <img
    src='./figures/birth-death_trig-polynomial_2.png'
    alt='image'>
    <figcaption>Figure: Using cohomology to align beats of an ECG signal.</figcaption>
</p>

The green horizontal dashed line drawn on the left figure is the $b(\tau_\star)$ as predicted.

For the more general case of $\tau \neq \tau_\star$, there doesn't seem to be a clean and explicit formula for the shape of the curve besides using the expression $\max_i\|\mathcal{E}f(t_{i+1}) - \mathcal{E}f(t_i)\|$, nor can we show that the local minima at $\tau_\star$ is in fact a global one (which it is most likely not as the embedding may have self loops or other weird behaviors).