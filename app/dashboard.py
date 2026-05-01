import dash
from dash import dcc, html
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import os
import random

app = dash.Dash(__name__, suppress_callback_exceptions=True)

# Placeholder data for UI preview since the dashboard relies on notebook outputs
conf_matrix_data = [[2671, 126], [84, 2631]]
roc_data = pd.DataFrame({'fpr': [0.0, 0.1, 0.2, 1.0], 'tpr': [0.0, 0.95, 0.98, 1.0]})
metrics_data = pd.DataFrame({
    'Metric': ['Precision', 'Recall', 'F1-Score', 'Precision', 'Recall', 'F1-Score'],
    'Class': ['Parasitized', 'Parasitized', 'Parasitized', 'Uninfected', 'Uninfected', 'Uninfected'],
    'Score': [0.97, 0.95, 0.96, 0.95, 0.97, 0.96]
})
triage_data = pd.DataFrame({'Zone': ['GREEN', 'YELLOW', 'RED'], 'Count': [4500, 500, 512]})


def generate_cm_fig():
    fig = px.imshow(conf_matrix_data, text_auto=True, color_continuous_scale='Blues',
                    labels=dict(x="Predicted", y="Actual"),
                    x=['Parasitized', 'Uninfected'], y=['Parasitized', 'Uninfected'])
    fig.update_layout(title="Confusion Matrix")
    return fig

def generate_roc_fig():
    fig = px.line(roc_data, x='fpr', y='tpr', title="ROC Curve (AUC = 0.99)")
    fig.add_shape(type='line', line=dict(dash='dash'), x0=0, x1=1, y0=0, y1=1)
    return fig

def generate_metrics_fig():
    fig = px.bar(metrics_data, x='Metric', y='Score', color='Class', barmode='group',
                 title="Classification Metrics per Class")
    return fig

def generate_triage_pie():
    fig = px.pie(triage_data, values='Count', names='Zone', title='Triage Zone Distribution',
                 color='Zone', color_discrete_map={'GREEN': '#a1d99b', 'YELLOW': '#fee08b', 'RED': '#fc8d59'})
    return fig

app.layout = html.Div(children=[
    html.H1(children='Malaria Diagnostics Dashboard'),
    dcc.Tabs([
        dcc.Tab(label='Model Performance', children=[
            html.Div([
                dcc.Graph(figure=generate_cm_fig(), style={'display': 'inline-block', 'width': '50%'}),
                dcc.Graph(figure=generate_roc_fig(), style={'display': 'inline-block', 'width': '50%'}),
            ]),
            dcc.Graph(figure=generate_metrics_fig(), style={'width': '60%', 'margin': '0 auto'})
        ]),
        dcc.Tab(label='Uncertainty & Triage', children=[
            dcc.Graph(figure=generate_triage_pie(), style={'width': '60%', 'margin': '0 auto'}),
            html.P("Notice: Interactive Scatter Plot and KDE distribution depends on full results file `results/uncertainty_results.csv`", style={'textAlign': 'center'})
        ]),
        dcc.Tab(label='Live Prediction', children=[
            html.H3("Upload Interface"),
            dcc.Upload(id='upload-image', children=html.Div(['Drag and Drop or ', html.A('Select Files')]),
                       style={'width': '50%', 'height': '60px', 'lineHeight': '60px', 'borderWidth': '1px',
                              'borderStyle': 'dashed', 'borderRadius': '5px', 'textAlign': 'center', 'margin': '10px auto'}),
            html.Div(id='output-image-upload', style={'textAlign': 'center'})
        ])
    ])
])

if __name__ == '__main__':
    print("Saving dashboard preview to reports/dashboard_preview.png (assuming plotly-orca/kaleido installed)")
    try:
        import plotly.io as pio
        os.makedirs('../reports', exist_ok=True)
        pio.write_image(generate_triage_pie(), '../reports/dashboard_preview.png')
    except:
        pass
    app.run_server(debug=True, port=8050)
