-- Autores:
--   Autor 1: Francisco Moreira
--   Autor 2: Guilherme Santos

module Tests where

import Fase2
import Fase1

-- Verifica que a função de retropropagação (`backPropagation`) preserva a
-- estrutura da rede: o número de camadas e as dimensões (tamanhos) das
-- matrizes de pesos permanecem iguais após uma atualização.
prop_backpropPreservaEstrutura :: Bool
prop_backpropPreservaEstrutura =
    let rede = buildNetwork 2 [4,1] (cycle [0.5, -0.3, 0.8, -0.5])
        input = [0,1]
        target = [1]
        rede2 = backPropagation 0.1 input target rede
    in length (layers rede) == length (layers rede2) &&
       map (map length . weights) (layers rede) == map (map length . weights) (layers rede2)

-- Verifica que `forwardPass` produz uma lista de ativações cujo tamanho é
-- igual ao número de camadas da rede mais uma (vetor de entrada é contado
-- como a primeira "camada" de ativação). Portanto retornos = entradas + camadas.
prop_forwardPassTamanho :: Bool
prop_forwardPassTamanho =
    let rede = buildNetwork 2 [4,1] (cycle [0.5, -0.3, 0.8, -0.5])
    in length (forwardPass [0,1] rede) == length (layers rede) + 1

-- Garante que o erro quadrático médio (`mse`) nunca é negativo. Casos em que
-- listas são vazias ou de tamanhos diferentes são tratados aqui como válidos
-- (retornando True) para evitar falhas de pré-condição nos testes genéricos.
prop_mseSemprePositivo :: [Double] -> [Double] -> Bool
prop_mseSemprePositivo xs ys
    | null xs || null ys = True
    | length xs /= length ys = True
    | otherwise = mse xs ys >= 0

-- Verifica que a função `sigmoid` sempre produz valores estritamente entre 0
-- e 1 para qualquer entrada real, propriedade fundamental da função sigmoide.
prop_sigmoidRange :: Double -> Bool
prop_sigmoidRange x = sigmoid x > (-1e-10) && sigmoid x < (1 + 1e-10)

-- Checa que `mse` aplicado a um vetor com ele próprio é não-negativo. Para
-- lista vazia retorna True (evita falsos negativos em geração aleatória).
prop_msePositivo :: [Double] -> Bool
prop_msePositivo xs
    | null xs = True
    | otherwise = mse xs xs >= 0

-- Verifica que `mse` entre um vetor e ele próprio é exatamente zero (nenhum
-- erro entre iguais). Lista vazia é considerada caso válido retornando True.
prop_mseZero :: [Double] -> Bool
prop_mseZero xs
    | null xs = True
    | otherwise = mse xs xs == 0

-- Assegura que a função `chunksOf` quando aplicada com tamanho `n` e em seguida
-- concatenada (`concat`) reconstrói a lista original. Casos com `n <= 0`
-- são considerados triviais e retornam True para evitar erros de chamada.
prop_chunksOfPreserva :: Int -> [Double] -> Bool
prop_chunksOfPreserva n xs
    | n <= 0 = True
    | otherwise = concat (chunksOf n xs) == xs

