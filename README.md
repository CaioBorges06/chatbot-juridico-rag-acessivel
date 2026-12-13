# Assistente Jurídico — Entenda seus Direitos

Protótipo de assistente virtual jurídico desenvolvido como parte do Trabalho de Conclusão de Curso **“O uso da Inteligência Artificial no acesso à informação jurídica para mulheres vítimas de violência contra a mulher no Brasil”**, do curso de Sistemas de Informação da Instituição Toledo de Ensino (ITE).

O projeto investiga o uso de Inteligência Artificial, Processamento de Linguagem Natural (PLN) e Geração Aumentada por Recuperação (RAG) para apoiar o acesso e a compreensão de informações jurídicas relacionadas aos direitos das mulheres e às situações de violência.

> **Importante — versão utilizada no TCC:** os resultados, a descrição da arquitetura e a avaliação apresentados no trabalho acadêmico foram produzidos com base em uma versão específica do código-fonte. O conteúdo deste repositório corresponde à versão de referência disponibilizada para consulta e pode não estar atualizado em relação ao estado atual do projeto. Alterações posteriores no código, nas bibliotecas, nos serviços externos ou nas fontes legislativas podem fazer com que a versão mais recente apresente comportamento diferente daquele avaliado no TCC. Para reproduzir ou conferir os resultados acadêmicos, utilize a versão/commit identificado como referência do trabalho, e não presuma que a versão mais recente seja idêntica à versão avaliada.

## Objetivo

Oferecer uma interface conversacional na qual o usuário possa formular perguntas em linguagem natural e receber respostas informativas sobre legislação relacionada à violência contra a mulher. O protótipo busca apresentar explicações em linguagem simples e indicar os dispositivos e as fontes legislativas utilizados na resposta.

O sistema tem finalidade **informativa e experimental**. Não presta consultoria jurídica, não substitui advogadas(os), Defensoria Pública ou serviços especializados e não deve ser utilizado como única base para decisões jurídicas ou situações de risco.

## Tecnologias utilizadas

- **Python** — implementação da aplicação e do fluxo RAG.
- **Google Colab** — ambiente utilizado no desenvolvimento do protótipo.
- **Google GenAI / Gemini** — reformulação contextual de consultas e geração das respostas.
- **scikit-learn** — representação TF-IDF e cálculo de similaridade de cosseno.
- **Requests** — obtenção das páginas legislativas.
- **BeautifulSoup** — extração e limpeza do conteúdo HTML.
- **Gradio** — interface web em formato de chat.
- **CSS** — personalização visual da interface.

## Base legislativa

A versão de referência utiliza oito fontes legislativas obtidas no portal oficial do Planalto:

1. Lei Maria da Penha — Lei nº 11.340/2006.
2. Código Penal — Decreto-Lei nº 2.848/1940.
3. Lei nº 14.132/2021 — perseguição (*stalking*).
4. Lei nº 13.718/2018 — importunação sexual e outros temas.
5. Lei nº 13.772/2018.
6. Lei nº 14.188/2021 — Programa Sinal Vermelho.
7. Lei nº 14.245/2021 — Lei Mariana Ferrer.
8. Lei nº 13.642/2018.

Os textos são obtidos das páginas oficiais durante a execução do código. Portanto, a disponibilidade da aplicação e o conteúdo carregado dependem da conexão com a internet e da disponibilidade das páginas de origem. A versão do texto legislativo recuperada em uma execução pode variar conforme atualizações feitas nas páginas oficiais.

## Funcionamento geral

O protótipo organiza o processamento em duas etapas principais:

1. **Recuperação:** obtém os textos legislativos, realiza a limpeza do HTML, organiza o conteúdo por artigos e divide trechos extensos em fragmentos (*chunks*). Os fragmentos são representados por TF-IDF, com recursos baseados em palavras e caracteres. A consulta também pode passar por normalização e expansão lexical. A similaridade de cosseno e critérios complementares são utilizados para ordenar os trechos mais relevantes.
2. **Geração:** os trechos selecionados são enviados como contexto ao modelo Gemini, juntamente com a pergunta e, quando pertinente, o histórico da conversa. O modelo gera uma resposta em linguagem simples e pode indicar as fontes legislativas utilizadas.

O código também contém uma função de diagnóstico que permite observar os trechos recuperados antes da geração da resposta.

## Estrutura do repositório

A estrutura pode variar conforme os arquivos efetivamente adicionados ao repositório. No mínimo, recomenda-se disponibilizar:

```text
.
├── README.md
└── codigo_apendice_tcc_revisado.py
```

Se o código for mantido em um notebook do Google Colab, o arquivo `.ipynb` também poderá ser incluído como material complementar. Identifique claramente qual arquivo e qual versão correspondem à implementação utilizada no TCC.

## Configuração e execução

### Requisitos

- Python 3.
- Conexão com a internet.
- Chave de API válida para o serviço Google Gemini.

### Dependências

Instale as bibliotecas utilizadas pelo código:

```bash
pip install google-genai gradio beautifulsoup4 requests scikit-learn
```

### Chave de API

O código procura a chave no ambiente por meio da variável `CHAVE_4`. No Google Colab, também tenta recuperá-la dos Segredos do ambiente com esse mesmo nome.

**Não coloque sua chave de API diretamente no código, no README ou em arquivos enviados ao GitHub.** Configure-a como variável de ambiente ou como segredo privado do ambiente de execução.

### Execução

Depois de configurar as dependências e a chave, execute o arquivo Python em um ambiente com acesso à internet:

```bash
python codigo_apendice_tcc_revisado.py
```

No Google Colab, carregue o código em uma célula ou notebook, configure o segredo `CHAVE_4` e execute as células na ordem. A aplicação utiliza o Gradio para disponibilizar a interface. A configuração atual do código solicita a criação de um link compartilhável do Gradio (`share=True`); tenha cuidado ao divulgar esse link e encerre a execução quando não precisar mais dele.

> A execução depende de serviços externos e de limites de uso da API Gemini. Por isso, a instalação das dependências, isoladamente, não garante que a aplicação possa ser executada sem configurar a chave, a conexão e os serviços necessários.

## Privacidade e uso responsável

- A descrição da interface informa que a pergunta e o histórico da conversa são enviados ao Gemini para processamento.
- Evite inserir nomes, endereços, telefones, documentos ou outros dados pessoais e sensíveis.
- Não utilize o protótipo como canal de emergência nem como substituto de atendimento jurídico ou de proteção.
- As respostas são geradas automaticamente e podem conter omissões, imprecisões ou referências inadequadas. Confira sempre a legislação e procure orientação profissional para situações concretas.
- O protótipo foi avaliado em situações simuladas; essa avaliação não demonstra, por si só, sua eficácia em situações reais nem a compreensão das respostas pelo público-alvo.

## Avaliação descrita no TCC

A avaliação acadêmica relatada no trabalho compreendeu nove casos de teste, totalizando dezesseis perguntas. As respostas foram analisadas qualitativamente segundo quatro critérios:

- adequação da resposta;
- continuidade do contexto;
- clareza da linguagem;
- fundamentação e citações.

O trabalho relata maior consistência nos critérios de adequação e continuidade, com limitações mais evidentes na clareza e na fundamentação e citações. A pesquisa possui caráter exploratório e utilizou situações simuladas, sem participação do público-alvo ou de avaliadores externos.

## Relação entre o repositório e o TCC

Este repositório tem a finalidade de permitir a consulta ao código-fonte relacionado ao protótipo descrito no TCC. **A versão de referência do código é aquela que serviu de base para o desenvolvimento, os testes e a análise apresentados no trabalho acadêmico.** O repositório pode receber correções ou atualizações depois da conclusão do TCC; consequentemente, a versão disponível em uma data posterior pode não reproduzir exatamente o ambiente, as dependências, as fontes carregadas ou os resultados obtidos durante a pesquisa.

Para manter a rastreabilidade acadêmica, recomenda-se identificar uma versão específica do repositório (por exemplo, uma *tag* ou *release* denominada `versao-tcc`) e registrar no trabalho o endereço permanente dessa versão ou o identificador do commit correspondente. Se ainda não houver uma versão marcada, não afirme que o estado mais recente do repositório é necessariamente o mesmo que foi avaliado.

## Citação e referência acadêmica

Ao mencionar o código no TCC, indique que ele está disponível neste repositório e informe o endereço da versão de referência. Um modelo a preencher:

> BRISOLA, Caio Felipe Borges. **Assistente Jurídico — Entenda seus Direitos: código-fonte do protótipo**. GitHub, [ano da versão]. Disponível em: [URL permanente do repositório ou da versão]. Acesso em: [dia mês ano].

Ajuste a referência às orientações do manual de trabalhos acadêmicos da instituição e aos dados efetivos da publicação no GitHub.

## Autoria e contexto acadêmico

- **Autor do trabalho:** Caio Felipe Borges Brisola.
- **Orientador:** Anderson Francisco Talon.
- **Curso:** Sistemas de Informação.
- **Instituição:** Instituição Toledo de Ensino (ITE).
- **Trabalho:** *O uso da Inteligência Artificial no acesso à informação jurídica para mulheres vítimas de violência contra a mulher no Brasil*.

---

Este projeto é um protótipo acadêmico desenvolvido para fins de pesquisa e demonstração.
