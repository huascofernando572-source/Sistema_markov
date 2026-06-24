import numpy as np

def matriz_transicion(frecuencias):

    frecuencias=np.array(frecuencias,dtype=float)

    suma=frecuencias.sum(axis=1)

    return frecuencias/suma[:,None]


def matriz_n_pasos(P,n):

    return np.linalg.matrix_power(P,n)


def distribucion_futura(pi0,P,n):

    return np.dot(pi0,np.linalg.matrix_power(P,n))


def vector_estacionario(P):

    valores,vectores=np.linalg.eig(P.T)

    indice=np.argmin(np.abs(valores-1))

    vector=np.real(vectores[:,indice])

    return vector/vector.sum()


def matriz_fundamental(Q):

    I=np.eye(Q.shape[0])

    return np.linalg.inv(I-Q)


def probabilidades_absorcion(N,R):

    return np.dot(N,R)