import networkx as nx

# 1. Create a blank city map (Graph)
city_grid = nx.Graph()

# 2. Add our locations (Nodes) and give them a starting water pressure
city_grid.add_node("Water Tank", type="source", pressure=100)
city_grid.add_node("Valve A", type="valve", pressure=95)
city_grid.add_node("Hospital", type="critical", pressure=90)
city_grid.add_node("Valve B", type="valve", pressure=90)
city_grid.add_node("Neighborhood", type="residential", pressure=85)

# 3. Connect them with pipes (Edges)
city_grid.add_edges_from([
    ("Water Tank", "Valve A"),
    ("Valve A", "Hospital"),
    ("Valve A", "Valve B"),
    ("Valve B", "Neighborhood")
])

# 4. Prove it works by printing the network details
print("--- HydroGuard City Network Initialized ---")
print(f"Total Locations (Nodes): {city_grid.number_of_nodes()}")
print(f"Total Pipes (Edges): {city_grid.number_of_edges()}")
print("\nList of Pipes:")
for pipe in city_grid.edges():
    print(f" -> Pipe connects: {pipe[0]} <---> {pipe[1]}")