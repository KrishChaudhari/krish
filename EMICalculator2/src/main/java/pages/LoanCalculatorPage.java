package pages;

import org.openqa.selenium.*;
import org.openqa.selenium.support.FindBy;

import java.util.List;

public class LoanCalculatorPage extends BasePage {

    @FindBy(xpath = "//a[@id='menu-item-dropdown-2696']")
    private WebElement loanCalcMenu;

    @FindBy(xpath = "//li[@id='menu-item-2423']/a")
    private WebElement loanCalcOption;

    @FindBy(id = "loanamount")
    private WebElement loanAmount;

    @FindBy(id = "loaninterest")
    private WebElement loanInterest;

    @FindBy(id = "loanterm")
    private WebElement loanTenure;

    @FindBy(xpath = "//input[@id='loanfees']")
    private WebElement loanFees;

    @FindBy(xpath = "//div[@id='leschemewrapper']/div/div/div/div/label[1]")
    private WebElement loanScheme;

    @FindBy(xpath = "//td[@id='year2026']")
    private WebElement year2026;

    @FindBy(css = "#year2025")
    private WebElement year2025;

    @FindBy(xpath = "//*[@id='monthyear2025']/td/div/table/tbody/tr[1]")
    private WebElement firstRow2025;

    // Constructor: initialize page elements
    public LoanCalculatorPage(WebDriver driver) {
        super(driver);
    }

    // Open Loan Calculator page
    public void openLoanCalculator() {
        click(loanCalcMenu);
        click(loanCalcOption);
    }

    // Enter loan amount
    public void setLoanAmount(String amount) { typeWithSelectAll(loanAmount, amount); }

    // Enter loan interest
    public void setLoanInterest(String interest) { typeWithSelectAll(loanInterest, interest); }

    // Enter loan tenure
    public void setLoanTenure(String tenure) { typeWithSelectAll(loanTenure, tenure); }

    // Enter loan fees
    public void setLoanFees(String fees) { typeWithSelectAll(loanFees, fees); }

    // Select loan scheme
    public void selectLoanScheme() { click(loanScheme); }

    // Scroll to year 2026
    public void scrollToYear2026() { scrollIntoView(year2026); }

    // Click year 2025
    public void clickYear2025() { click(year2025); }

    // Get first row values (Principal, Interest) for 2025
    public String[] getFirstMonthRow2025() {
        List<WebElement> cols = firstRow2025.findElements(By.tagName("td"));
        return new String[]{cols.get(1).getText(), cols.get(2).getText()};
    }
}
