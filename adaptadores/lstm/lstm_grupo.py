"""LSTM do grupo (LSTM/lstm_meses.py), reproduzida para gerar a previsão de CADA pregão.

O script do grupo grava só a acurácia de cada bloco. Aqui a lógica é a mesma, copiada do original:
  - rede: LSTM(100, return_sequences) -> Dropout(0,2) -> LSTM(100) -> Dropout(0,2) -> Dense(3, softmax);
    adam, categorical_crossentropy, lote 32, shuffle=False, pesos de classe 'balanced';
  - rótulo: 0 = queda, 1 = estável, 2 = alta (próximo fechamento contra o atual), calculado
    separadamente no treino e na validação, como no original;
  - sequências: X = fechamentos [i, i+look_back), y = rótulo[i+look_back]  (create_sequences);
  - avaliação deslizante: em cada bloco, um modelo NOVO é treinado com as `num_train_seqs` sequências
    anteriores (janela que desliza), MinMaxScaler ajustado só nesse treino, até LSTM_BLOCK_EPOCHS
    épocas com EarlyStopping(paciência 15, validation_split 0,1), e prevê o bloco seguinte.

Decisões do projeto (reunião de 25/11/2026 e conversa de 06/12/2026), todas configuráveis:
  - janela de treino de 12 meses (o caso "1y" do original, que lá está comentado);
  - blocos de teste de 1 mês (30 sequências, como no caso "3m"), para retreinar todo mês;
  - o último bloco incompleto do ano também é previsto (no original ele é descartado, e com
    blocos de 3 meses ficariam ~out-dez sem previsão);
  - look_back = 5;
  - preços ajustados por eventos (o original usa `preult` bruto do MongoDB).

Treino inicial: no original ele serve só para medir quantas épocas rodou e limitar as épocas dos
blocos a min(épocas executadas, LSTM_BLOCK_EPOCHS). Com EarlyStopping de paciência 15 ele roda no
mínimo 16 épocas (e 100 quando não há validação), então o limite é sempre LSTM_BLOCK_EPOCHS (10).
Por isso ele é omitido aqui: o resultado não muda e economiza o treino mais caro.
"""
from __future__ import annotations

import numpy as np

CLASSE_PARA_VOTO = {2: 1, 1: 0, 0: -1}        # alta -> +1, estável -> 0, queda -> -1
EARLY_STOPPING_PATIENCE = 15
BATCH_SIZE = 32


def rotulos(close: np.ndarray, faixa: float = 0.0) -> np.ndarray:
    """0 desce, 1 estável, 2 sobe (próximo contra atual). O último fica 1, como no np.where original.

    faixa = 0 é o original (estável só com preço igual). Com faixa > 0 (ex.: 0,005 = ±0,5%),
    variações de até ±faixa contam como estável.
    """
    prox = np.append(close[1:], np.nan)
    if faixa <= 0:
        return np.where(prox > close, 2, np.where(prox < close, 0, 1))
    r = prox / close - 1
    return np.where(r > faixa, 2, np.where(r < -faixa, 0, 1))


def create_sequences(data, labels, look_back):
    X, y = [], []
    for i in range(len(data) - look_back):
        X.append(data[i:i + look_back])
        y.append(labels[i + look_back])
    return np.array(X), np.array(y)


def make_class_weight(y, num_classes=3):
    from sklearn.utils.class_weight import compute_class_weight
    weights = {i: 1.0 for i in range(num_classes)}
    try:
        classes_present = np.unique(y)
        cw = compute_class_weight('balanced', classes=classes_present, y=y)
        for c, w in zip(classes_present, cw):
            weights[int(c)] = float(w)
    except Exception:  # noqa: BLE001
        pass
    return weights


def build_lstm_model(input_shape):
    from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
    from tensorflow.keras.models import Model
    input_layer = Input(shape=input_shape)
    x = LSTM(100, return_sequences=True)(input_layer)
    x = Dropout(0.2)(x)
    x = LSTM(100, return_sequences=False)(x)
    x = Dropout(0.2)(x)
    output_layer = Dense(3, activation='softmax')(x)
    model = Model(inputs=input_layer, outputs=output_layer)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model


def prever_ano(close_treino: np.ndarray, close_val: np.ndarray, look_back: int = 5,
               dias_bloco: int = 30, epocas_bloco: int = 10, ultimo_bloco_parcial: bool = True,
               faixa: float = 0.0):
    """Previsão de cada sequência do ano de validação.

    Devolve uma lista de dicts com:
      j            índice da sequência em X_comb;
      fim_janela   índice (no vetor treino+validação) do último fechamento visto pela rede (dia t);
      alvo         índice do dia cujo rótulo é previsto: rótulo[t+1] = direção de t+1 para t+2;
      classe, p0, p1, p2, bloco.
    """
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.utils import to_categorical

    close_values = close_treino.reshape(-1, 1)
    val_close_values = close_val.reshape(-1, 1)
    tr_trend, val_trend = rotulos(close_treino, faixa), rotulos(close_val, faixa)

    X_train_raw, _ = create_sequences(close_values, tr_trend, look_back)
    num_train_seqs = len(X_train_raw)
    if num_train_seqs == 0:
        return []

    combined_close = np.vstack([close_values, val_close_values])
    combined_trend = np.concatenate([tr_trend, val_trend])
    X_comb, y_comb = create_sequences(combined_close, combined_trend, look_back)
    train_seq_end = len(close_values) - look_back
    idx = max(train_seq_end, 0)
    saida, bloco = [], 0
    while idx < len(X_comb):
        fim = idx + dias_bloco
        if fim > len(X_comb):
            if not ultimo_bloco_parcial:
                break
            fim = len(X_comb)
        train_seqs = min(num_train_seqs, idx)
        if train_seqs <= 0:
            break
        X_tr, y_tr = X_comb[idx - train_seqs: idx], y_comb[idx - train_seqs: idx]
        X_te = X_comb[idx: fim]

        scaler = MinMaxScaler(feature_range=(0, 1))
        scaler.fit(X_tr.reshape(-1, 1))
        X_tr_m = scaler.transform(X_tr.reshape(-1, 1)).reshape(X_tr.shape)[..., None]
        X_te_m = scaler.transform(X_te.reshape(-1, 1)).reshape(X_te.shape)[..., None]

        model = build_lstm_model((look_back, 1))
        if len(X_tr_m) > 10:
            cb = [EarlyStopping(monitor='val_loss', patience=EARLY_STOPPING_PATIENCE,
                                restore_best_weights=True, verbose=0)]
            vs = 0.1
        else:
            cb = [EarlyStopping(monitor='loss', patience=max(1, EARLY_STOPPING_PATIENCE // 3),
                                restore_best_weights=True, verbose=0)]
            vs = 0.0
        model.fit(X_tr_m, to_categorical(y_tr, num_classes=3), epochs=epocas_bloco, batch_size=BATCH_SIZE,
                  validation_split=vs, shuffle=False, verbose=0,
                  class_weight=make_class_weight(y_tr, num_classes=3), callbacks=cb)
        probs = model(X_te_m, training=False).numpy()
        for k, p in enumerate(probs):
            j = idx + k
            saida.append({"j": j, "fim_janela": j + look_back - 1, "alvo": j + look_back,
                          "classe": int(np.argmax(p)), "p0": float(p[0]), "p1": float(p[1]),
                          "p2": float(p[2]), "bloco": bloco})
        idx += dias_bloco
        bloco += 1
    return saida
