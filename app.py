
with tab_rules:
    st.markdown("### Discovering Associations via Apriori")
    st.markdown("<div class='insight-text'>Discover relationships between flood-causing weather systems, affected barangays, seasonal timing, and damage outcomes.</div>", unsafe_allow_html=True)
    
    txn_df = df_f.dropna(subset=['Barangay'])
    transactions = []
    for _, row in txn_df.iterrows():
        txn = [f"Barangay={row['Barangay']}", f"Cause={row['Flood_Cause']}", f"Severity={row['Severity']}"]
        if pd.notna(row['Season']) and row['Season'] != 'Unknown':
            txn.append(f"Season={row['Season']}")
        if pd.notna(row['Month']):
            txn.append(f"Month={row['Month']}")
        transactions.append(set(txn))

    if len(transactions) >= 5:
        freq = simple_apriori(transactions, min_support=0.05)
        rules = generate_rules(freq, min_confidence=0.3)

        st.markdown(f"<div class='insight-text'>The Apriori algorithm generated <b>{len(freq)}</b> frequent itemsets and <b>{len(rules)}</b> rules using a minimum support of 0.05 and minimum confidence of 0.3.</div>", unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        c1.metric("Frequent Itemsets", len(freq))
        c2.metric("Rules Mined", len(rules))
        c3.metric("Transactions", len(transactions))

        if rules:
            rules_df = pd.DataFrame([{
                'Antecedent': ', '.join(sorted(r['antecedent'])),
                'Consequent': ', '.join(sorted(r['consequent'])),
                'Support': round(r['support'], 4),
                'Confidence': round(r['confidence'], 4),
                'Lift': round(r['lift'], 4)
            } for r in rules]).sort_values(['Lift', 'Confidence'], ascending=False)
            st.dataframe(rules_df.head(30), use_container_width=True, height=400)

            fig, ax = plt.subplots(figsize=(9, 5))
            sc = ax.scatter(rules_df['Support'], rules_df['Confidence'], c=rules_df['Lift'], cmap='plasma', s=100, alpha=0.85, edgecolors='white', linewidth=1.5)
            plt.colorbar(sc, label='Lift')
            ax.set_xlabel("Support")
            ax.set_ylabel("Confidence")
            ax.set_title("Support vs Confidence Scatter")
            ax.grid(alpha=0.2, linestyle='--')
            sns.despine()
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("No rules met the current thresholds.")
    else:
        st.info("Not enough transactions for Association Rules.")

with tab_recommendations:
    st.markdown("### Data-Driven Preparedness Recommendations")
    st.markdown("<div class='insight-text'>These recommendations are generated based on the patterns and trends identified in the previous tabs.</div>", unsafe_allow_html=True)
    
    top_brgy = df_f['Barangay'].value_counts().idxmax() if not df_f.empty else 'N/A'
    top_cause = df_f['Flood_Cause'].value_counts().idxmax() if not df_f.empty else 'N/A'
    top_month = df_f['Month'].value_counts().idxmax() if df_f['Month'].notna().any() else 'N/A'
    high_sev_pct = (df_f['Severity'] == 'High').sum() / max(len(df_f), 1) * 100

    st.markdown(f"<div class='insight-text'><b>1. Concentration of Flood Risk:</b> A small group of barangays accounts for a disproportionate share of all recorded flood events and damage. The barangay with the highest frequency is <b>{top_brgy}</b>. The LGU should prioritize budget allocation and infrastructure projects in these areas.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight-text'><b>2. Seasonal Risk Calendar:</b> Flood occurrences are not uniformly distributed. The most frequently recorded flood month is <b>{top_month}</b>. Preparedness measures, resource prepositioning, and community awareness campaigns should be intensified leading up to this peak flood month.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight-text'><b>3. Weather System Advisories:</b> The most frequently recorded flood-causing weather system is <b>{top_cause}</b>. Specific advisories and automatic protocols for flood monitoring should be triggered when PAGASA reports this weather system.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight-text'><b>4. Barangay-Specific Risk Mitigation:</b> Priority for resource allocation and evacuation infrastructure should be given to the Tier 1 barangays identified by the clustering algorithm in the High-Risk tab.</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='insight-text'><b>5. Rapid Severity Assessment:</b> The decision tree model provides a clear set of rules for the MDRRMO to quickly assess the potential severity of an incoming flood event based on initial damage and impact reports ({high_sev_pct:.1f}% of historical events are High severity).</div>", unsafe_allow_html=True)

with tab_weather:
    st.markdown("### Weather Context")
    st.markdown("<div class='insight-text'>Weather observations are recorded as a multi-day window per flood event block. The analysis below correlates those observations with flood severity and impact.</div>", unsafe_allow_html=True)

    wdf = df_f.dropna(subset=['Rainfall_mm', 'Water_Level_Ft'])

    if len(wdf) > 5:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-box"><h3>Avg Rainfall</h3><h2>{wdf["Rainfall_mm"].mean():.1f} mm</h2></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-box"><h3>Peak Rainfall</h3><h2>{wdf["Rainfall_mm"].max():.1f} mm</h2></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-box"><h3>Avg Wind</h3><h2>{wdf["Wind_kmh"].mean():.1f} km/h</h2></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric-box"><h3>Avg Pressure</h3><h2>{wdf["Pressure_mb"].mean():.1f} mb</h2></div>', unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(7, 5))
            hue_order = [s for s in ['High', 'Moderate', 'Low'] if s in wdf['Severity'].unique()]
            sns.scatterplot(data=wdf, x='Rainfall_mm', y='Water_Level_Ft', hue='Severity', hue_order=hue_order, palette={'High': '#dc2626', 'Moderate': '#f59e0b', 'Low': '#10b981'}, ax=ax, s=80, alpha=0.8)
            ax.set_title("Rainfall vs. Flood Water Level")
            ax.set_xlabel("Rainfall (mm)")
            ax.set_ylabel("Water Level (ft)")
            sns.despine()
            st.pyplot(fig)

        with col2:
            fig, ax = plt.subplots(figsize=(7, 5))
            corr_cols = ['Rainfall_mm', 'Wind_kmh', 'Pressure_mb', 'Temperature', 'Water_Level_Ft', 'Families_Affected']
            corr = wdf[corr_cols].apply(pd.to_numeric, errors='coerce')
            sns.heatmap(corr.corr(), annot=True, fmt='.2f', cmap='RdBu_r', center=0, ax=ax, cbar_kws={'label': 'Pearson r'}, annot_kws={"size": 9})
            ax.set_title("Correlation: Weather vs. Flood Impact")
            plt.tight_layout()
            st.pyplot(fig)

        fig, ax = plt.subplots(figsize=(10, 6))
        wdf_sorted = wdf.sort_values('Rainfall_mm', ascending=False).head(20).copy()
        
        def make_label(row):
            b = row['Barangay']
            m = row['Weather_Month'] if pd.notna(row['Weather_Month']) else row['Month']
            y = row['Weather_Year'] if pd.notna(row['Weather_Year']) else row['Year']
            
            m_str = str(m)[:3] if pd.notna(m) else ""
            y_str = str(int(y)) if pd.notna(y) else ""
            
            date_part = f"{m_str} {y_str}".strip()
            return f"{b} ({date_part})" if date_part else b
            
        wdf_sorted['Event_Label'] = wdf_sorted.apply(make_label, axis=1)
        
        sns.barplot(data=wdf_sorted, x='Rainfall_mm', y='Event_Label', hue='Severity', 
                    palette={'High': '#dc2626', 'Moderate': '#f59e0b', 'Low': '#10b981'}, 
                    ax=ax, dodge=False)
        
        ax.set_title("Top 20 Highest Rainfall Events")
        ax.set_xlabel("Rainfall (mm)")
        ax.set_ylabel("Barangay (Event Date)")
        sns.despine()
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown(f"<div class='insight-text'>Average rainfall during flood events: <b>{wdf['Rainfall_mm'].mean():.1f} mm</b>. Peak rainfall observed: <b>{wdf['Rainfall_mm'].max():.1f} mm</b>. Average wind speed: <b>{wdf['Wind_kmh'].mean():.1f} km/h</b>.</div>", unsafe_allow_html=True)
    else:
