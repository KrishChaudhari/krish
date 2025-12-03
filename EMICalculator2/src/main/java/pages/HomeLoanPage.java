package pages;
 
import org.openqa.selenium.*;
import org.openqa.selenium.support.FindBy;
import java.util.List;
 
public class HomeLoanPage extends BasePage {
 
   @FindBy(xpath = "//li[@id='home-loan']")
   private WebElement homeLoanTab;
 
   @FindBy(id = "loanamount")
   private WebElement loanAmount;
 
   @FindBy(id = "loaninterest")
   private WebElement loanInterest;
 
   @FindBy(id = "loanterm")
   private WebElement loanTenure;
 
   @FindBy(xpath = "//td[@id='year2026']")
   private WebElement year2026;
 
   @FindBy(css = "#year2025")
   private WebElement year2025;
 
   // Constructor
   public HomeLoanPage(WebDriver driver) {
       super(driver);
   }
 
   // Actions
   public void openHomeLoanTab() {
       click(homeLoanTab);
   }
 
   public void setLoanAmount(String amount) {
       type(loanAmount, amount);
   }
 
   public void setLoanInterest(String interest) {
      typeWithSelectAll(loanInterest, interest);
   }
 
   public void setLoanTenure(String tenure) {
      typeWithSelectAll(loanTenure, tenure);
   }
 
   public void scrollToYear2026() {
       scrollIntoView(year2026);
   }
 
   // ✅ Click toggle for 2025 using JS for reliability
   public void clickYear2025() {
      scrollIntoView(year2025);
       jsClick(year2025);
   }
 
   // ✅ Fetch first row data for 2025
   public String[] FirstMonthRow2025() {
      List<WebElement> cols = driver.findElements(By.xpath("//tr[@id='monthyear2025']//table/tbody/tr[1]/td"));
       return new String[]{cols.get(1).getText(), cols.get(2).getText()};
   }
 
   // ✅ Helper for JS click
   private void jsClick(WebElement element) {
      ((JavascriptExecutor) driver).executeScript("arguments[0].click();", element);
   }
}