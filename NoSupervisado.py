import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
# Crear grafo
G = nx.Graph()

# Estaciones (nodos)
estaciones = [
    "Central", "San Pedro", "Los Olivos", "Universidad",
    "Industrial", "Norte", "Sur", "Parque", "Estadio"
]

# Agregarlas al grafo
G.add_nodes_from(estaciones)

# Conexiones con distancias (edged weighted)
conexiones = [
    ("Central", "San Pedro", 5),
    ("San Pedro", "Los Olivos", 4),
    ("Los Olivos", "Universidad", 6),
    ("Central", "Industrial", 3),
    ("Industrial", "Universidad", 2),
    ("San Pedro", "Industrial", 7),
    ("Universidad", "Norte", 5),
    ("Norte", "Central", 10),
    ("Central", "Sur", 8),
    ("Sur", "Parque", 4),
    ("Parque", "Estadio", 3),
    ("Estadio", "Universidad", 9)
]

# Agregar conexiones con peso
for a, b, d in conexiones:
    G.add_edge(a, b, weight=d)

# Calcular la ruta más rápida (Dijkstra)
inicio = "Central"
destino = "Estadio"

ruta = nx.shortest_path(G, source=inicio, target=destino, weight="weight")
dist_total = nx.shortest_path_length(G, source=inicio, target=destino, weight="weight")

print(f"Ruta más rápida de {inicio} a {destino}:")
print(" ➤", ruta)
print("Distancia total:", dist_total, "km")

# --------------------
# Graficar el grafo
# --------------------
pos = nx.spring_layout(G, seed=42)

plt.figure(figsize=(10, 6))
nx.draw_networkx_nodes(G, pos, node_size=900, node_color="#4fa3ff")
nx.draw_networkx_labels(G, pos, font_size=9, font_weight="bold")
nx.draw_networkx_edges(G, pos, width=2)

# Mostrar pesos (distancias)
labels = nx.get_edge_attributes(G, 'weight')
nx.draw_networkx_edge_labels(G, pos, edge_labels=labels)

plt.title("Mapa del Sistema de Transporte")
plt.axis("off")
plt.show()







# Crear DataFrame (dataset)
df = pd.DataFrame(conexiones, columns=["origen", "destino", "distancia"])
print("\n--- DATASET ---")
print(df)


# Métricas para aprendizaje no supervisado
features = pd.DataFrame({
    "estacion": list(G.nodes()),
    "degree": [val for (_, val) in G.degree()],
    "closeness": list(nx.closeness_centrality(G).values()),
    "betweenness": list(nx.betweenness_centrality(G).values()),
    "eigenvector": list(nx.eigenvector_centrality(G).values())
})

print("\n--- FEATURES DE LAS ESTACIONES ---")
print(features)


from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Preparar datos
X = features.drop(columns=["estacion"])
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-means con 3 grupos
kmeans = KMeans(n_clusters=3, random_state=42)
features["cluster"] = kmeans.fit_predict(X_scaled)

print("\n--- CLÚSTERES ---")
print(features)


# Visualización de clústeres en el grafo
plt.figure(figsize=(10, 6))

colores = ["#ff6b6b", "#4ecdc4", "#1a535c"]  # colores para 3 clusters

nx.draw_networkx(
    G,
    pos,
    with_labels=True,
    node_color=[colores[c] for c in features["cluster"]],
    node_size=900,
    font_weight="bold"
)

plt.title("Clustering No Supervisado de Estaciones")
plt.axis("off")
plt.show()