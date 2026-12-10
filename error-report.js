function errorReport(result) {
  const labels = {
    none: 'エラーなし',
    deviation: '逸脱',
    excessive_deviation: '過大な逸脱',
    pointerup_mid_path: '経路途中で操作終了',
    near_goal_with_exit: 'ゴール付近で操作終了（coreExitMsあり）',
    near_goal_missing: 'ゴール付近で操作終了（coreExitMsなし）'
  };
  const section = node('section', undefined, 'panel');
  const rows = result.errorReport.map(r => [
    labels[r.category] || r.category, r.selected, r.er, r.other, r.selected - r.other
  ]);
  section.append(node('h2', 'エラー種別ごとの採用・除外レポート'),
    node('p', '過大な逸脱・経路途中での操作終了は全指標から除外。ゴール付近での操作終了はcoreExitMsがある試行のみ採用候補です。'),
    node('p', 'ほかの除外設定も適用した件数です。選択区間の逸脱はERの分子に ' + result.errorCount + ' 件含まれます。'),
    table(['エラー種別', '選択範囲内', 'ER対象', 'MTなどの対象', 'MTなどから除外'], rows));
  return section;
}
