import numpy as np

## Dados do problema
gama = 1.0
mu = 1.0
N_x = 10
N_y = 10
L_x = 1.0
L_y = 1.0
h = 1.0
rho = 1.0
Re = 100  ## 100 ou 1000

U = Re * mu / (rho * h)

dx = L_x/N_x
dy = L_y/N_y


## Inputs pessoais para o problema
dt = 0.1
t = 0.0
n = 0

#Limite para verificar se atingiu o equilíbrio no volume de controle
TOL = 1.0e-6
max_iter = 100
N_steps = 10000

# Limite para verificar se atingiu o regime permanente
TOL_t = 1.0e-5
lista_phi_t = []
lista_t = []

## Criação de vetores
x_values = np.linspace(dx/2, L_x - dx/2, N_x) ## Vetor posição X dos centros dos V.C.
y_values = np.linspace(dy/2, L_y - dy/2, N_y) ## Vetor posição Y dos centros dos V.C.


## Vetores de Velocidade e Pressão
u_values = np.zeros((N_x+1, N_y))
v_values = np.zeros((N_x, N_y+1))
u_values_old = u_values.copy()
v_values_old = v_values.copy()
u_values_iter = u_values.copy()
v_values_iter = v_values.copy()
p_values = np.zeros((N_x, N_y))

## Vetores para Temperatura
phi_values = np.zeros((N_x, N_y)) ## Vetor da variável da iteração atual para cada V.C. (inicialmente zero)
phi_values_old = phi_values.copy() ## Vetor de variável do t anterior para cada V.C.(inicialmente zero)
phi_values_iter = phi_values.copy() ## Vetor de variável da iteração anterior para cada V.C.(inicalmente zero)

## Vetores dos coeficientes em u, v, P e T
AP_u = np.zeros((N_x + 1,N_y))
AW_u = np.zeros((N_x + 1,N_y))
AE_u = np.zeros((N_x + 1,N_y))
AN_u = np.zeros((N_x + 1,N_y))
AS_u = np.zeros((N_x + 1,N_y))
BP_u = np.zeros((N_x + 1,N_y))
d_u = np.zeros((N_x + 1,N_y))
u_hat = np.zeros((N_x + 1,N_y))

AP_v = np.zeros((N_x,N_y + 1))
AW_v = np.zeros((N_x,N_y + 1))
AE_v = np.zeros((N_x,N_y + 1))
AN_v = np.zeros((N_x,N_y + 1))
AS_v = np.zeros((N_x,N_y + 1))
BP_v = np.zeros((N_x,N_y + 1))
d_v = np.zeros((N_x,N_y + 1))
v_hat = np.zeros((N_x,N_y + 1))

AP_p = np.zeros((N_x,N_y))
AW_p = np.zeros((N_x,N_y))
AE_p = np.zeros((N_x,N_y))
AN_p = np.zeros((N_x,N_y))
AS_p = np.zeros((N_x,N_y))
BP_p = np.zeros((N_x,N_y))

AP_arr = np.zeros((N_x,N_y))
AW_arr = np.zeros((N_x,N_y))
AE_arr = np.zeros((N_x,N_y))
AN_arr = np.zeros((N_x,N_y))
AS_arr = np.zeros((N_x,N_y))
BP_arr = np.zeros((N_x,N_y))

## Definições da dinâmica do problema
transiente = True ## Define se será avaliado o problema com transiente (True) ou no regime permanente (False)
metodo = "tdma"
esquema = "wuds"

## Condiçoes de contorno
phi_CC_left = 1.0
phi_CC_bot = 1.0
phi_CC_top = 2.0
phi_CC_right = 1.0

u_CC_left = 0.0
u_CC_bot = 0.0
u_CC_top = U
u_CC_right = 0.0

v_CC_left = 0.0
v_CC_bot = 0.0
v_CC_top = 0.0
v_CC_right = 0.0

## Avaliando o resíduo
RES_cons_massa = np.zeros((N_x,N_y)) ## Vetor de resíduo para cada V.C.

M_P = rho * dx * dy
M_P_0 = rho * dx * dy #Considerando rho constante

if transiente == True:
    A_P_0 = M_P_0/dt
    A_P_T = M_P/dt
else:
    A_P_0 = 0.0
    A_P_T = 0.0

## Calculando coeficientes de u
for j in range (N_y):
    for i in range  (1 , N_x):

        u_e = 0.5 * (u_values_iter[i,j] + u_values_iter[i+1,j])
        u_w = 0.5 * (u_values_iter[i,j] + u_values_iter[i-1,j])
        v_n = 0.5 * (v_values_iter[i,j+1] + v_values_iter[i-1,j+1])
        v_s = 0.5 * (v_values_iter[i,j] + v_values_iter[i-1,j])

        Pe_e = rho * u_e * dx/mu
        Pe_w = rho * u_w * dx/mu
        Pe_n = rho * v_n * dy/mu
        Pe_s = rho * v_s * dy/mu


        if esquema =="wuds":
            alfa_e = Pe_e**2/(10 + 2*(Pe_e**2)) * np.sign(Pe_e)
            alfa_w = Pe_w**2/(10 + 2*(Pe_w**2)) * np.sign(Pe_w)
            alfa_n = Pe_n**2/(10 + 2*(Pe_n**2)) * np.sign(Pe_n)
            alfa_s = Pe_s**2/(10 + 2*(Pe_s**2)) * np.sign(Pe_s)

            beta_e = (1 + 0.005 * (Pe_e**2))/(1 + 0.05 * (Pe_e**2))
            beta_w = (1 + 0.005 * (Pe_w**2))/(1 + 0.05 * (Pe_w**2))
            beta_n = (1 + 0.005 * (Pe_n**2))/(1 + 0.05 * (Pe_n**2))
            beta_s = (1 + 0.005 * (Pe_s**2))/(1 + 0.05 * (Pe_s**2))

        AE_u[i,j] = - rho * dy * u_e * (0.5 - alfa_e) + (beta_e * mu * dy/dx)
        AW_u[i,j] = + rho * dy * u_w * (0.5 + alfa_w) + (beta_w * mu * dy/dx)
        AN_u[i,j] = - rho * dx * v_n * (0.5 - alfa_n) + (beta_n * mu * dx/dy)
        AS_u[i,j] = + rho * dx * v_s * (0.5 + alfa_s) + (beta_s * mu * dx/dy)

        BP_u[i,j] = A_P_0 * u_values_old[i,j]
        AP_u[i,j] = AW_u[i,j] + AE_u[i,j] + AN_u[i,j] + AS_u[i,j] + A_P_T

        if j == N_y - 1:
            AN_u[i,j] = 0.0
            AP_u[i,j] = AW_u[i,j] + AE_u[i,j] + AS_u[i,j] + A_P_T + 2 * mu * dx/dy
            BP_u[i,j] = BP_u[i,j] + (2 * mu * dx/dy * u_CC_top)

        if j == 0:
            AS_u[i,j] = 0.0
            AP_u[i,j] = AW_u[i,j] + AE_u[i,j] + AN_u[i,j] + A_P_T + 2 * mu * dx/dy
            BP_u[i,j] = BP_u[i,j] + (2 * mu * dx/dy * u_CC_bot)
        d_u[i,j] = dy/AP_u[i,j]

## Calculando coeficientes de v
for j in range (1 , N_y):
    for i in range  (N_x):

        u_e = 0.5 * (u_values_iter[i+1,j] + u_values_iter[i+1,j-1])
        u_w = 0.5 * (u_values_iter[i,j] + u_values_iter[i,j-1])
        v_n = 0.5 * (v_values_iter[i,j] + v_values_iter[i,j+1])
        v_s = 0.5 * (v_values_iter[i,j-1] + v_values_iter[i,j])

        Pe_e = rho * u_e * dx/mu
        Pe_w = rho * u_w * dx/mu
        Pe_n = rho * v_n * dy/mu
        Pe_s = rho * v_s * dy/mu

        if esquema =="wuds":
            alfa_e = Pe_e**2/(10 + 2*(Pe_e**2)) * np.sign(Pe_e)
            alfa_w = Pe_w**2/(10 + 2*(Pe_w**2)) * np.sign(Pe_w)
            alfa_n = Pe_n**2/(10 + 2*(Pe_n**2)) * np.sign(Pe_n)
            alfa_s = Pe_s**2/(10 + 2*(Pe_s**2)) * np.sign(Pe_s)

            beta_e = (1 + 0.005 * (Pe_e**2))/(1 + 0.05 * (Pe_e**2))
            beta_w = (1 + 0.005 * (Pe_w**2))/(1 + 0.05 * (Pe_w**2))
            beta_n = (1 + 0.005 * (Pe_n**2))/(1 + 0.05 * (Pe_n**2))
            beta_s = (1 + 0.005 * (Pe_s**2))/(1 + 0.05 * (Pe_s**2))

        AE_v[i,j] = - rho * dy * u_e * (0.5 - alfa_e) + (beta_e * mu * dy/dx)
        AW_v[i,j] = + rho * dy * u_w * (0.5 + alfa_w) + (beta_w * mu * dy/dx)
        AN_v[i,j] = - rho * dx * v_n * (0.5 - alfa_n) + (beta_n * mu * dx/dy)
        AS_v[i,j] = + rho * dx * v_s * (0.5 + alfa_s) + (beta_s * mu * dx/dy)

        BP_v[i,j] = A_P_0 * v_values_old[i,j]
        AP_v[i,j] = AW_v[i,j] + AE_v[i,j] + AN_v[i,j] + AS_v[i,j] + A_P_T

        if i == 0:
            AW_v[i,j] = 0.0
            AP_v[i,j] = AE_v[i,j] + AN_v[i,j] + AS_v[i,j] + A_P_T + 2 * mu * dy/dx
            BP_v[i,j] = BP_v[i,j] + (2 * mu * dy/dx * v_CC_left)

        if i == N_x - 1:
            AE_v[i,j] = 0.0
            AP_v[i,j] = AW_v[i,j] + AN_v[i,j] + AS_v[i,j] + A_P_T + 2 * mu * dy/dx
            BP_v[i,j] = BP_v[i,j] + (2 * mu * dy/dx * v_CC_right)
        d_v[i,j] = dx/AP_v[i,j]

## u_hat
for j in range(N_y):
    for i in range(1, N_x):
        if j == N_y - 1:      # tampa: AN_u = 0 (efeito de U já está em BP_u)
            u_hat[i,j] = (AE_u[i,j]*u_values_iter[i+1,j] + AW_u[i,j]*u_values_iter[i-1,j]
                          + AN_u[i,j]*u_CC_top + AS_u[i,j]*u_values_iter[i,j-1]
                          + BP_u[i,j]) / AP_u[i,j]
        elif j == 0:          # fundo: AS_u = 0
            u_hat[i,j] = (AE_u[i,j]*u_values_iter[i+1,j] + AW_u[i,j]*u_values_iter[i-1,j]
                          + AN_u[i,j]*u_values_iter[i,j+1] + AS_u[i,j]*u_CC_bot
                          + BP_u[i,j]) / AP_u[i,j]
        else:                 # interior
            u_hat[i,j] = (AE_u[i,j]*u_values_iter[i+1,j] + AW_u[i,j]*u_values_iter[i-1,j]
                          + AN_u[i,j]*u_values_iter[i,j+1] + AS_u[i,j]*u_values_iter[i,j-1]
                          + BP_u[i,j]) / AP_u[i,j]

## v_hat
for j in range(1, N_y):
    for i in range(N_x):
        if i == N_x - 1:      # parede direita: AE_v = 0
            v_hat[i,j] = (AE_v[i,j]*v_CC_right + AW_v[i,j]*v_values_iter[i-1,j]
                          + AN_v[i,j]*v_values_iter[i,j+1] + AS_v[i,j]*v_values_iter[i,j-1]
                          + BP_v[i,j]) / AP_v[i,j]
        elif i == 0:          # parede esquerda: AW_v = 0
            v_hat[i,j] = (AE_v[i,j]*v_values_iter[i+1,j] + AW_v[i,j]*v_CC_left
                          + AN_v[i,j]*v_values_iter[i,j+1] + AS_v[i,j]*v_values_iter[i,j-1]
                          + BP_v[i,j]) / AP_v[i,j]
        else:                 # interior
            v_hat[i,j] = (AE_v[i,j]*v_values_iter[i+1,j] + AW_v[i,j]*v_values_iter[i-1,j]
                          + AN_v[i,j]*v_values_iter[i,j+1] + AS_v[i,j]*v_values_iter[i,j-1]
                          + BP_v[i,j]) / AP_v[i,j]

## Coeficientes da pressão
for j in range(N_y):
    for i in range(N_x):

        # coeficientes e velocidades "chapéu" nas faces (caso interior)
        AE_p[i,j] = rho * dy * d_u[i+1,j]
        AW_p[i,j] = rho * dy * d_u[i,j]
        AN_p[i,j] = rho * dx * d_v[i,j+1]
        AS_p[i,j] = rho * dx * d_v[i,j]

        u_hat_e = u_hat[i+1,j]
        u_hat_w = u_hat[i,j]
        v_hat_n = v_hat[i,j+1]
        v_hat_s = v_hat[i,j]

        # paredes: velocidade conhecida, não depende da pressão
        if i == 0:                  # parede esquerda
            AW_p[i,j] = 0.0
            u_hat_w = u_CC_left
        if i == N_x - 1:            # parede direita
            AE_p[i,j] = 0.0
            u_hat_e = u_CC_right
        if j == 0:                  # fundo
            AS_p[i,j] = 0.0
            v_hat_s = v_CC_bot
        if j == N_y - 1:            # tampa (v = 0; a tampa só tem u)
            AN_p[i,j] = 0.0
            v_hat_n = v_CC_top

        AP_p[i,j] = AE_p[i,j] + AW_p[i,j] + AN_p[i,j] + AS_p[i,j]

        BP_p[i,j] = - ( rho * dy * (u_hat_e - u_hat_w) + rho * dx * (v_hat_n - v_hat_s) )


## TDMA
n_varreduras = 20      

for k_p in range(n_varreduras):

    ## ---------- Varredura em x (linha a linha) ----------
    for j in range(N_y):
        Am = np.zeros(N_x);
        Bm = np.zeros(N_x);
        Cm = np.zeros(N_x)
        Dm = np.zeros(N_x);
        Pm = np.zeros(N_x);
        Qm = np.zeros(N_x)

        for i in range(N_x):
            # vizinhos norte e sul vão para o termo independente
            if j == 0:                          # fundo: sem vizinho sul
                p_N = p_values[i,j+1]
                p_S = 0.0
            elif j == N_y - 1:                # tampa: sem vizinho norte
                p_N = 0.0
                p_S = p_values[i,j-1]
            else:
                p_N = p_values[i,j+1]
                p_S = p_values[i,j-1]

            Am[i] = AP_p[i,j]
            Bm[i] = -AE_p[i,j]
            Cm[i] = -AW_p[i,j]
            Dm[i] = AN_p[i,j]*p_N + AS_p[i,j]*p_S + BP_p[i,j]

            if i == 0:
                Pm[i] = -Bm[i]/Am[i]
                Qm[i] =  Dm[i]/Am[i]
            else:
                Pm[i] = -Bm[i]/(Am[i] + Cm[i]*Pm[i-1])
                Qm[i] = (Dm[i] - Cm[i]*Qm[i-1])/(Am[i] + Cm[i]*Pm[i-1])

        # retrossubstituição
        p_values[N_x-1, j] = Qm[N_x-1]
        for i in range(N_x-2, -1, -1):
            p_values[i,j] = Pm[i]*p_values[i+1,j] + Qm[i]

    ## ---------- Varredura em y (coluna a coluna) ----------
    for i in range(N_x):
        Am = np.zeros(N_y);  Bm = np.zeros(N_y);  Cm = np.zeros(N_y)
        Dm = np.zeros(N_y);  Pm = np.zeros(N_y);  Qm = np.zeros(N_y)

        for j in range(N_y):
            # vizinhos leste e oeste vão para o termo independente
            if i == 0:                          # parede esquerda: sem vizinho oeste
                p_E = p_values[i+1,j];
                p_W = 0.0
            elif i == N_x - 1:                  # parede direita: sem vizinho leste
                p_E = 0.0;
                p_W = p_values[i-1,j]
            else:
                p_E = p_values[i+1,j];
                p_W = p_values[i-1,j]

            Am[j] = AP_p[i,j]
            Bm[j] = -AN_p[i,j]
            Cm[j] = -AS_p[i,j]
            Dm[j] = AE_p[i,j]*p_E + AW_p[i,j]*p_W + BP_p[i,j]

            if j == 0:
                Pm[j] = -Bm[j]/Am[j]
                Qm[j] =  Dm[j]/Am[j]
            else:
                Pm[j] = -Bm[j]/(Am[j] + Cm[j]*Pm[j-1])
                Qm[j] = (Dm[j] - Cm[j]*Qm[j-1])/(Am[j] + Cm[j]*Pm[j-1])

        p_values[i, N_y-1] = Qm[N_y-1]
        for j in range(N_y-2, -1, -1):
            p_values[i,j] = Pm[j]*p_values[i,j+1] + Qm[j]

## Fixar o nível da pressão (só diferenças importam)
p_values = p_values - p_values[0,0]

## Correção de u
for j in range(N_y):
    for i in range(1, N_x):
        u_values[i,j] = u_hat[i,j] - d_u[i,j] * (p_values[i,j] - p_values[i-1,j])

## Correção de v
for j in range(1, N_y):
    for i in range(N_x):
        v_values[i,j] = v_hat[i,j] - d_v[i,j] * (p_values[i,j] - p_values[i,j-1])



'''
variacao = 999999.0
while (variacao > TOL_t) and (n < N_steps): ## Avançar no tempo até regime permanente
    k_iter = 0
    RESIDUAL = 999999.0
    phi_values_iter = phi_values_old.copy()
    while (RESIDUAL > TOL) and k_iter < max_iter: ## Fazer as iterações até convergir ou até o limite
        for j in range(N_y):
            Am = np.zeros(N_x)
            Bm = np.zeros(N_x)
            Cm = np.zeros(N_x)
            Dm = np.zeros(N_x)
            Pm = np.zeros(N_x)
            Qm = np.zeros(N_x)
            for i in range(N_x): ## Varrer todos os V.C
                M_P = rho * dx * dy
                M_P_0 = rho * dx * dy #Considerando rho constante

                if transiente == True:
                    A_P_0 = M_P_0/dt
                    A_P_T = M_P/dt
                else:
                    A_P_0 = 0.0
                    A_P_T = 0.0

                if i == 0: ## CC. esquerda
                    A_e = gama * dy/dx
                    A_n = gama * dx/dy
                    A_s = rho * v * dx + gama * dx/dy
                    A_w = 0.0
                    B_P = A_P_0 * phi_values_old[i , j] + (((2 * gama * dy/dx) + rho * u * dy)* phi_CC_left)
                    A_P = A_P_T + A_e + A_w + A_n + A_s + (2 * gama * dy/dx) + rho * u * dy

                    phi_W = 0.0
                    phi_E = phi_values_iter[i+1 , j]

                    if j == 0: ## CC. canto esquerdo inferior
                        A_s = 0.0
                        phi_S = 0.0
                        B_P = A_P_0 * phi_values_old[i , j] + (((2 * gama * dx/dy) + rho * v * dx)* phi_CC_bot) + (((2 * gama * dy/dx) + rho * u * dy)* phi_CC_left)
                        A_P = A_P_T + A_e + A_w + A_n + A_s + ((2 * gama * dx/dy) + rho * v * dx) + ((2 * gama * dy/dx) + rho * u * dy)
                    else:
                        phi_S = phi_values[i , j-1]
                    if j == (N_y-1): ## CC. canto esquerdo superior
                        A_n = 0.0
                        phi_N = 0.0
                        A_P = A_P_T + A_e + A_w + A_n + A_s + ((2 * gama * dy/dx) + rho * u * dy)
                    else:
                        phi_N = phi_values_iter[i , j+1]
                    
                    # Gauss: phi_values[i , j] = (A_w * phi_W + A_e * phi_E + A_n * phi_N + A_s * phi_S + B_P) / A_P

                elif i == (N_x-1): ## CC. direita
                    A_w = rho * u * dy + gama * dy/dx
                    A_n = gama * dx/dy
                    A_s = rho * v * dx + gama * dx/dy
                    A_e = 0.0
                    B_P = A_P_0 * phi_values_old[i,j]
                    A_P = A_P_T + A_e + A_w + A_n + A_s

                    phi_W = phi_values[i-1 , j]
                    phi_E = 0.0

                    if j == 0: ## CC canto direito inferior
                        A_s = 0.0
                        phi_S = 0.0
                        B_P = A_P_0 * phi_values_old[i , j] + (((2 * gama * dx/dy) + rho * v * dx) * phi_CC_bot)
                        A_P = A_P_T + A_e + A_w + A_n + A_s + (2 * gama * dx/dy) + rho * v * dx
                    else:
                        phi_S = phi_values[i , j-1]
                    if j == (N_y-1): ## CC. canto direito superior
                        A_n = 0.0
                        phi_N = 0.0
                        A_P = A_P_T + A_e + A_w + A_n + A_s
                    else:
                        phi_N = phi_values_iter[i , j+1]

                    # Gauss: phi_values[i , j] = (A_w * phi_W + A_e * phi_E + A_n * phi_N + A_s * phi_S+ B_P) / A_P
                
                else: ## Volumes internos
                    A_e = gama * dy/dx
                    A_w = gama * dy/dx + rho * u * dy
                    A_n = gama * dx/dy
                    A_s = gama * dx/dy + rho * v * dx
                    B_P = A_P_0 * phi_values_old[i , j]
                    A_P = A_P_T + A_e + A_w + A_n + A_s

                    phi_W = phi_values[i - 1 , j]
                    phi_E = phi_values_iter[i + 1, j]

                    if j == 0: ##CC inferior
                        A_s = 0.0
                        phi_S = 0.0
                        B_P = A_P_0 * phi_values_old[i , j] + (((rho * v * dx) + (2 * gama * dx/dy)) * phi_CC_bot)
                        A_P = A_P_T + A_e + A_w + A_n + A_s + (rho * v * dx) + (2 * gama * dx/dy)
                    else:
                        phi_S = phi_values[i , j-1]

                    if j == N_y-1: 
                        A_n = 0.0
                        phi_N = 0.0
                        A_P = A_P_T + A_e + A_w + A_n + A_s
                    else:
                        phi_N = phi_values_iter[i , j+1]
                    
                    # Gauss: phi_values[i , j] = (A_w * phi_W + A_e * phi_E + A_n * phi_N + A_s * phi_S + B_P) / A_P

                ## Correção adiada: diferença CDS - UDS nas faces internas (com phi da iteração anterior)
                if esquema == "cds":
                    phi_P_it = phi_values_iter[i , j]
                    corr = 0.0
                    if i < N_x-1:   ## face leste
                        corr = corr + rho * u * dy * (phi_values_iter[i+1 , j] - phi_P_it)/2
                    if i > 0:       ## face oeste
                        corr = corr - rho * u * dy * (phi_P_it - phi_values_iter[i-1 , j])/2
                    if j < N_y-1:   ## face norte
                        corr = corr + rho * v * dx * (phi_values_iter[i , j+1] - phi_P_it)/2
                    if j > 0:       ## face sul
                        corr = corr - rho * v * dx * (phi_P_it - phi_values_iter[i , j-1])/2
                    B_P = B_P - corr

                if esquema == "tvd-vanleer":
                    corr = 0.0
                    if i < N_x-1:   ## face leste
                        if abs(phi_values_iter[i+1,j]-phi_values_iter[i,j]) > 1.0e-12:
                            if i > 0:
                                r = ((phi_values_iter[i , j]- phi_values_iter[i -1 , j])/(phi_values_iter[i+1 , j] - phi_values_iter[i , j]))
                            else:
                                r = ((phi_values_iter[i , j] - phi_CC_left)/(phi_values_iter[i+1 , j] - phi_values_iter[i , j]))
                            csi = (r + np.abs(r))/(1 + np.abs(r))
                        else:
                            csi = 0.0
                        phi_f = phi_values_iter[i , j] + csi*0.5*(phi_values_iter[i+1,j] - phi_values_iter[i , j])
                        corr = corr + rho * u * dy * (phi_f - phi_values_iter[i,j])
                    if i > 0:       ## face oeste
                        if abs(phi_values_iter[i,j]-phi_values_iter[i-1,j]) > 1.0e-12:
                            if i > 1:
                                r = ((phi_values_iter[i -1, j]- phi_values_iter[i - 2 , j])/(phi_values_iter[i , j] - phi_values_iter[i - 1, j]))
                            else:
                                r = ((phi_values_iter[i -1, j]- phi_CC_left)/(phi_values_iter[i , j] - phi_values_iter[i - 1, j]))
                            csi = (r + np.abs(r))/(1 + np.abs(r))
                        else:
                            csi=0.0
                        phi_f = phi_values_iter[i - 1 , j] + csi * 0.5 * (phi_values_iter[i,j] - phi_values_iter[i - 1, j])
                        corr = corr - rho * u * dy * (phi_f - phi_values_iter[i-1 , j])
   
                    if j < N_y-1:   ## face norte
                        if abs(phi_values_iter[i,j+1]-phi_values_iter[i,j]) > 1.0e-12:
                            if j > 0:
                                r = ((phi_values_iter[i , j]- phi_values_iter[i , j-1])/(phi_values_iter[i , j+1] - phi_values_iter[i , j]))
                            else:
                                r = ((phi_values_iter[i , j] - phi_CC_bot)/(phi_values_iter[i , j+1] - phi_values_iter[i , j]))
                            csi = (r + np.abs(r))/(1 + np.abs(r))
                        else:
                            csi = 0.0
                        phi_f = phi_values_iter[i , j] + csi*0.5*(phi_values_iter[i,j+1] - phi_values_iter[i , j])
                        corr = corr + rho * v * dx * (phi_f - phi_values_iter[i,j])
                    if j > 0:       ## face sul de P (interna): U = SS, C = S, D = P
                        if abs(phi_values_iter[i,j]-phi_values_iter[i,j-1]) > 1.0e-12:
                            if j > 1:
                                r = ((phi_values_iter[i , j-1]- phi_values_iter[i , j-2])/(phi_values_iter[i , j] - phi_values_iter[i , j-1]))
                            else:
                                r = ((phi_values_iter[i , j-1]- phi_CC_bot)/(phi_values_iter[i , j] - phi_values_iter[i , j-1]))
                            csi = (r + np.abs(r))/(1 + np.abs(r))
                        else:
                            csi=0.0
                        phi_f = phi_values_iter[i , j-1] + csi * 0.5 * (phi_values_iter[i,j] - phi_values_iter[i , j-1])
                        corr = corr - rho * v * dx * (phi_f - phi_values_iter[i , j-1])
                        
                    B_P = B_P - corr

                AP_arr[i , j] = A_P
                AW_arr[i , j] = A_w
                AE_arr[i , j] = A_e
                AN_arr[i , j] = A_n
                AS_arr[i , j] = A_s
                BP_arr[i , j] = B_P

            #TDMA
                Am[i] = A_P
                Bm[i] = -A_e
                Cm[i] = -A_w
                Dm[i] = A_n * phi_N + A_s * phi_S + B_P
                if i == 0:
                    Qm[i] =Dm[i]/Am[i]
                    Pm[i] = -Bm[i]/Am[i]
                else:
                    Qm[i] = (Dm[i] - Cm[i]*Qm[i-1])/(Am[i]+ Cm[i]*Pm[i-1])
                    Pm[i] = -Bm[i]/(Am[i] +  Cm[i]*Pm[i-1])
            for ii in range(N_x):
                pos = N_x - 1 - ii
                if pos == N_x - 1:
                    phi_values[pos , j] = Qm[pos]
                else:                 
                    phi_values[pos , j] = Pm[pos] * phi_values[pos + 1, j] + Qm[pos]                
        #Calculando o resíduo em cada VC
        for j in range(N_y):
            for i in range(N_x):
                # Para todos os VC. temos BP e AP, porém nos volumes extremos em cada direção, pode não haver AW, AW, AN e AS.
                RES = BP_arr[i , j] - AP_arr[i , j] * phi_values[i , j] 
                if i > 0:
                    RES = RES + AW_arr[i , j] * phi_values[i-1 , j]
                if i < (N_x -1):
                    RES = RES + AE_arr[i , j] * phi_values[i+1, j]
                if j > 0:
                    RES = RES + AS_arr[i , j] * phi_values[i, j-1]
                if j < (N_y-1):
                    RES = RES + AN_arr[i, j] * phi_values[i, j+1]
                RESIDUAL_values[i,j] = np.abs(RES)
        #Encontrando o valor máximo de reíduo dentre todos os VC
        RESIDUAL = np.max(RESIDUAL_values)
        phi_values_iter = phi_values.copy()
        hist_res.append(RESIDUAL)
        k_iter+=1
    if RESIDUAL > TOL:
        print(f"Passo {n+1}: limite de iterações atingido, resíduo = {RESIDUAL: .3}")
    
    # Agora verificando se atingiu regime permanente
    t = t + dt
    lista_phi_t.append(phi_values.copy())
    lista_t.append(t)

    variacao = np.max(np.abs(phi_values - phi_values_old))
    phi_values_old = phi_values.copy()
    n = n + 1
    print(f"passo {n}, t = {t:.2f}, variação = {variacao:.2e}")
if variacao <= TOL_t:
    print(f"Regime permanente em {n} passos, t = {t:.3f}")
else:
    print(f"Limite de passos atingido")

tempos = np.array(lista_t)

for ts in [0.1, 0.5, 1.0]:
    k = int(np.argmin(np.abs(tempos - ts)))
    np.savetxt(f"resultados/phi_{esquema}_N{N_x}_t{ts:.1f}.txt", lista_phi_t[k], header=f"t={lista_t[k]:.4f} s | linhas i (x) colunas> j (y)")
np. savetxt(f"resultados/phi_{esquema}_N{N_x}_permanente.txt", phi_values, header=f"t = {t:.4f} s (regime permanente) | linhas i(x) , colunas: j(y)")

#np.savetxt(f"resultados/hist_{metodo}.txt", hist_res)
a=1 ## Apenas uma linha para permitir o debug
'''