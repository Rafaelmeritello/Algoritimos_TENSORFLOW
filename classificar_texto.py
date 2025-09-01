from xml.sax import parseString

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
mapa_classes = {
    0: 'telefone',
    1: 'ura',
    2: 'pabx',
    3: 'webex'
}


frases_de_entrada = [
    "A URA não reconhece as opções que eu digito no teclado.",
    "O áudio da ligação fica picotando constantemente.",
    "A chamada cai toda vez que tento transferir para outro ramal.",
    "A gravação da reunião não foi processada ou está indisponível para download.",
    "O compartilhamento de tela falha ou fica travado para quem assiste.",
    "Nenhum ramal consegue fazer ligações para números externos.",
    "O áudio está robotizado e com atraso para todos os participantes.",
    "A função 'Siga-me' não está redirecionando as chamadas para o meu celular.",
    "O teclado do aparelho não responde ao discar os números.",
    "Não consigo entrar na reunião, a tela fica 'Conectando' indefinidamente.",
    "Fico preso em um loop no menu principal e não consigo falar com um atendente.",
    "Meu aparelho não está dando sinal de linha.",
    "O display do meu telefone de mesa está apagado ou ilegível.",
    "O correio de voz não está gravando as mensagens quando o ramal está ocupado.",
    "Meu microfone não é detectado pelo Webex, embora funcione em outros aplicativos.",
    "Relatórios de chamadas não estão sendo gerados pelo sistema do PABX.",
    "As chamadas recebidas não estão sendo direcionadas para o grupo de atendimento correto.",
    "A outra pessoa na chamada não consegue me ouvir, o microfone parece mudo.",
    "Minha câmera de vídeo aparece como uma tela preta para os outros.",
    "O aplicativo do Webex fecha sozinho no meio da apresentação.",
    "A ligação cai exatamente quando a URA deveria me transferir.",
    "O volume do áudio está muito baixo, mesmo no máximo.",
    "A mensagem de saudação está cortada ou com o áudio ininteligível.",
    "Após digitar o protocolo, a URA fica muda e não prossegue.",
    "Estou ouvindo um eco muito forte da minha própria voz durante as ligações.",
    "Não consigo realizar uma chamada interna para outro ramal, só dá ocupado.",
    "O sistema não aceita meu CPF, diz que é inválido.",
    "O áudio nas chamadas entre ramais está com muito ruído e chiado.",
    "A opção para falar com o suporte técnico não está funcionando.",
    "Não consigo receber chamadas, o telefone não toca e vai direto para a caixa postal.",
    "Perdemos o acesso à interface de administração da central telefônica.",
    "Fico na música de espera por minutos e depois a chamada é encerrada automaticamente.",
    "Estou com um eco insuportável sempre que meu áudio não está no mudo.",
    "A bateria do telefone sem fio não está segurando carga.",
    "Não consigo ver a lista de participantes ou usar a função de chat.",
    "O consumo de CPU do meu computador fica em 100% quando entro em uma chamada.",
    "tá mudo aqui ngm me ouve",
    "a ligação tá caindo toda hora, que saco",
    "o som da chamada tá horrível, cheio de chiado",
    "não consigo ligar pra ninguém, só dá falha",
    "meu fone bluetooth não conecta no aparelho de jeito nenhum",
    "O identificador de chamadas parou de exibir os números.",
    "A lista de contatos sumiu do meu celular.",
    "O aparelho esquenta demais durante qualquer ligação.",
    "Não consigo colocar a chamada em espera.",
    "A qualidade do áudio no viva-voz está degradada.",
    "meu celular não pega sinal em casa",
    "o touch da tela parou de funcionar do nada",
    "o telefone simplesmente não liga mais",
    "essa maquininha não entende o que eu digito",
    "o menu fica repetindo e não me passa pra uma pessoa de verdade",
    "digito meu código e a gravação fala que tá errado",
    "a ligação caiu bem na hora de falar com a atendente",
    "que música de espera chata, esperei 20 min e nada",
    "A URA informa um saldo incorreto.",
    "Não há opção para cancelamento de serviço no menu.",
    "A transferência para o setor de vendas resulta em linha ocupada.",
    "o robô não me dá a opção que eu quero",
    "a ura desligou na minha cara",
    "sistema de atendimento eletrônico fora do ar",
    "ninguém consegue pegar ligação de fora aqui na empresa",
    "meu ramal não chama, vai direto pra caixa postal",
    "como faço pra transferir a ligação? o botão não funciona",
    "a central inteira caiu, estamos sem telefone",
    "o siga-me pro meu celular tá falhando direto",
    "A configuração 'não perturbe' do meu ramal não está sendo respeitada.",
    "Não é possível capturar uma chamada do ramal ao lado.",
    "O relatório de chamadas do mês passado veio incompleto.",
    "O ramal da recepção está completamente mudo.",
    "As chamadas externas não estão sendo gravadas.",
    "não consigo abrir minha câmera no webex",
    "o áudio tá cortando muito na call, não entendo nada",
    "a tela que meu chefe compartilhou tá congelada pra mim",
    "fui entrar na reunião e o app crashou",
    "não acho o link pra entrar na sala de reunião",
    "meu microfone fica se mutando sozinho",
    "o chat não carrega as mensagens novas",
    "A qualidade do vídeo está péssima, toda pixelada.",
    "Falha na sincronização com o calendário do Outlook.",
    "Os participantes convidados não receberam o convite da reunião.",
    "Ao realizar a chamada, é mostrado erro rf2",

    "Não escuto o tom de discagem ao tirar o fone do gancho.",
    "a chamada fica com um barulho estranho no fundo, tipo uma estática",
    "O celular reinicia sozinho sempre que tento fazer uma ligação.",
    "A tela de toque está com um atraso, demorando para responder.",
    "minha agenda de contatos não sincroniza com a conta do google",
    "Não consigo bloquear um número indesejado.",
    "a gravação pede pra digitar a opção mas não funciona",
    "O sistema eletrônico não me deu número de protocolo.",
    "A URA me direcionou para o setor errado duas vezes.",
    "A qualidade do áudio da gravação da URA é muito ruim.",
    "fala que meu pedido não existe quando eu digito o número",
    "A pesquisa de satisfação no final da chamada está travando.",
    "A música de espera da nossa central parou de tocar.",
    "Como eu configuro o desvio de chamada no meu ramal?",
    "O PABX não está registrando as chamadas perdidas.",
    "A transferência de chamada para um grupo de atendimento está caindo.",
    "o telefone do chefe não para de tocar, o 'não perturbe' não funciona",
    "Precisamos adicionar um novo ramal e não estamos conseguindo.",
    "Não recebi o email com o link da reunião do Webex.",
    "o fundo virtual fica piscando e não funciona direito",
    "A ferramenta de enquete não aparece para mim durante a apresentação.",
    "Fui removido da sala de reunião sem motivo aparente.",
    "o app do webex no celular tá muito lento",
    "Não consigo dar permissão de apresentador para outro participante.",
    "A lista de áudio não mostra quem está com o microfone aberto.",
    "Prezados, informo que após queda de energia, o telefone parou de funcionar.",
    "Depois que a luz caiu o PABX parou."
]


classificacoes_de_saida =classificacoes_completas = [
    1, 0, 2, 3, 3, 2, 3, 2, 0, 3, 1, 0, 0, 2, 3, 2, 2, 0, 3, 3,
    1, 0, 1, 1, 0, 2, 1, 2, 1, 0, 2, 1, 3, 0, 3, 3, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    0,

    0, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3,0,2
]





vectorizer = TfidfVectorizer()
X_tfidf = vectorizer.fit_transform(frases_de_entrada)


frases_vetorizadas = X_tfidf.toarray()


model = tf.keras.models.Sequential([
    tf.keras.layers.Dense(65,name='Camada_de_entendimento', activation='relu', input_shape=[len(frases_vetorizadas[0])]),
    tf.keras.layers.Dense(47,name='camada_de_compressao', activation='relu'),
    tf.keras.layers.Dense(4, name='camada_de_resumo', activation='softmax'),

])
from tensorflow.keras.optimizers import Adam

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])



from tensorflow.keras.callbacks import Callback
class classe_callback(Callback):
    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % 100 == 0 or epoch+1 == 10  or epoch+1 == 1:
            print(f"\n--- epoca {epoch + 1}  Perda: {logs['loss']:.8f} ")

print_callback = classe_callback()
model.fit(frases_vetorizadas, np.array(classificacoes_de_saida), epochs=305,
          callbacks=[print_callback], verbose=0)


novas_frases = [
    "A tela ficou toda preta de repente, ao tirar do gancho",
    "O atendimento automático pediu para eu aguardar na linha e depois desligou.",
    "A linha tronco do nosso PABX parece estar com todas as portas ocupadas.",
    "O link que me mandaram para a sala da reunião do Webex está quebrado.",
    "Tento ligar e a chamada vai direto pra caixa postal sem nem tocar.",
    "A voz do robô da URA está muito baixa e não consigo entender as opções.",
    "o webex fica pedindo pra atualizar no meio da call e trava tudo",
    "A conferência entre três ramais simplesmente não funciona.",
    "Digitei a opção 5 para o setor financeiro e a chamada caiu.",
    "Não consigo ativar a legenda automática na minha apresentação.",
    "preciso de um relatório de chamadas de um ramal específico e não acho onde tirar",
    "A função de levantar a mão para fazer uma pergunta não está visível para mim.",
    "o sistema de atendimento não tem a opção que eu preciso no menu"
]


gabarito_real = np.array([
    0, 1, 2, 3, 0, 1, 3, 2, 1, 3, 2, 3, 1
])
nova_vetorizada =vectorizer.transform(novas_frases)

previsao = model.predict(
    nova_vetorizada.toarray(),
)

#for i, layer in enumerate(model.layers):

  #  if layer.get_weights():
 #       weights, biases = layer.get_weights()

   #     print(f"\n# Camada {i}: {layer.name}")


      #  print(f'pesos - ${weights}')
    #else:
     #   print(f"\n# Camada {i}: {layer.name} (não possui pesos)")
    #print('----------------------------------------------')
#print('fim da demonstração dos pesos')



classes_preditas = np.argmax(previsao, axis=1)
print('previsao')
for i in range(len(novas_frases)):
    frase = novas_frases[i]
    classe_predita = classes_preditas[i]
    classe_real = gabarito_real[i]

    nome_classe_predita = mapa_classes[classe_predita]
    nome_classe_real = mapa_classes[classe_real]

    status = " certop" if classe_predita == classe_real else "Errado"


    print(f'frase: "{frase}" -> classe prevista: {nome_classe_predita} (código {classe_predita})')
    print(f'classe real: {nome_classe_real}')

    print(status)
    print('----------------------------------------------')
